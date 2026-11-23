"""MPII Human Pose：``RELATION.person_count`` / ``BEHAVIOR.posture`` /
``BEHAVIOR.activity``。**不提供 POSITION**（annorect 在视频帧上只框头）。

真值来源（``mpii_human_pose_v1_u12_1.mat``，**实测字段**，2026-11-21 核对）：

* ``RELEASE.annolist(i).annorect`` —— 该图**所有**被标注的人；长度即人数
  （⚠️ 没有 ``numotherpeople`` 字段，这是最容易踩的坑）；
* ``annorect(0).annopoints.point`` —— 16 关节（id/x/y）⇒ 站/坐/躺；
* ``RELEASE.act(i).act_name`` —— **逐图**的活动名（不是挂在 annolist 上），
  410 类里只有极少数能落进 schema（实测仅 ~42 张图），见
  ``mapping.MPII_ACTIVITY``；映射不到 ⇒ 该图不评 activity；
* ``annorect(0)`` 的 x1/y1/x2/y2 + 图像尺寸 ⇒ 九宫格（与 COCO 同口径：
  只对「最大的人」评分，这里取 annorect 的第一个人）。

⚠️ ``.mat`` 的字段在不同版本里有 ``struct`` / numpy 数组 / 空数组三种形态，
下面全部用 ``_take``/``_as_list`` 容错读取。
"""
from __future__ import annotations

import os
import random
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

from . import Sample, ensure_extracted, posture_from_joints, require
from ..mapping import mpii_activity

#: MPII 关节 id → 我们几何判据用的名字（只取需要的几个）。
JOINT_ID = {0: "right_ankle", 2: "right_hip", 3: "left_hip", 5: "left_ankle",
            12: "right_shoulder", 15: "left_shoulder"}


def _take(node: Any) -> Any:
    """把长度 1 的数组拍平成元素，长度 0 拍成 None。"""
    if node is None:
        return None
    try:
        n = len(node)
    except TypeError:
        return node
    if n == 0:
        return None
    return node[0] if n == 1 else node


def _as_list(node: Any) -> List[Any]:
    """``scipy`` 的 struct 数组 → list。单元素/无 ``__len__`` 的对象包成 list。

    ⚠️ ``_take`` 对长度 >1 的数组原样返回，所以这里必须按 ``__len__`` 判，
    不能只认 ``list``/``tuple``（``np.ndarray`` 两种都不是）。
    """
    if node is None:
        return []
    if isinstance(node, (list, tuple)):
        return list(node)
    if hasattr(node, "_fieldnames"):        # 单个 mat_struct
        return [node]
    if hasattr(node, "__len__") and not isinstance(node, str):
        return list(node)
    return [node]


def _sub(node: Any, name: str) -> Any:
    node = _take(node)
    return getattr(node, name, None) if node is not None else None


def _joints(annorect: Any) -> Dict[str, Tuple[float, float, int]]:
    pts = _sub(annorect, "annopoints")
    points = _sub(pts, "point")
    out: Dict[str, Tuple[float, float, int]] = {}
    for p in _as_list(points):
        pid = _take(getattr(p, "id", None))
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            continue
        name = JOINT_ID.get(pid)
        if not name:
            continue
        try:
            out[name] = (float(_take(getattr(p, "x", None))),
                         float(_take(getattr(p, "y", None))), 1)
        except (TypeError, ValueError):
            continue
    return out


def _act_name(acts: List[Any], i: int) -> str:
    """``RELEASE.act(i).act_name``；空数组/NaN 返回空串。"""
    if i >= len(acts):
        return ""
    a = _take(acts[i])
    nm = getattr(a, "act_name", None) if a is not None else None
    if isinstance(nm, str):
        return nm.strip()
    return ""


def _load_mat(path: str) -> Any:
    import scipy.io as sio
    mat = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    return _take(mat.get("RELEASE"))


def iter_samples(root: str, limit: int = 600, seed: int = 0,
                 **_kw: Any) -> Iterator[Sample]:
    base = os.path.join(root, "mpii_human_pose")
    ann_zip = require(os.path.join(base, "annotations.zip"), "MPII 标注")
    img_tar = require(os.path.join(base, "images.tar.gz"), "MPII 图片")
    ensure_extracted(ann_zip, ".mpii_ann.ok")
    ensure_extracted(img_tar, ".mpii_img.ok")
    mat_path = os.path.join(
        base, "mpii_human_pose_v1_u12_2", "mpii_human_pose_v1_u12_1.mat")
    require(mat_path, "MPII .mat")
    img_dir = os.path.join(base, "images")

    release = _load_mat(mat_path)
    annolist = _as_list(getattr(release, "annolist", None))
    if not annolist:
        raise RuntimeError("MPII .mat 里没有 annolist")
    acts = _as_list(getattr(release, "act", None))

    with_activity: List[Dict[str, Any]] = []
    with_others: List[Dict[str, Any]] = []
    n_bad = 0
    for i, item in enumerate(annolist):
        name = _sub(_sub(item, "image"), "name")
        if not name:
            n_bad += 1
            continue
        path = os.path.join(img_dir, str(name))
        if not os.path.exists(path):
            continue
        rects = _as_list(_sub(item, "annorect"))
        if not rects:
            continue
        gt: Dict[str, Any] = {"RELATION.person_count": len(rects)}
        quality = {"RELATION.person_count": "exact"}

        act = mpii_activity(_act_name(acts, i))
        if act:
            gt["BEHAVIOR.activity"] = act
            quality["BEHAVIOR.activity"] = "exact"

        posture = posture_from_joints(_joints(rects[0]))
        if posture:
            gt["BEHAVIOR.posture"] = posture
            quality["BEHAVIOR.posture"] = "auto"

        row = {"name": str(name), "path": path, "gt": gt, "quality": quality}
        if act:
            with_activity.append(row)
        if len(rects) >= 2:
            with_others.append(row)

    rng = random.Random(seed)
    rng.shuffle(with_activity)
    rng.shuffle(with_others)
    picked: List[Dict[str, Any]] = []
    seen = set()
    for row in with_activity[:limit // 2] + with_others[:limit // 2]:
        if row["name"] in seen:
            continue
        seen.add(row["name"])
        picked.append(row)
    if len(picked) < limit:
        pool = [r for r in with_activity + with_others if r["name"] not in seen]
        rng.shuffle(pool)
        picked.extend(pool[:limit - len(picked)])

    if n_bad:
        print(f"[mpii] 跳过 {n_bad} 条无 image.name 的标注", file=sys.stderr)

    # ⚠️ 不给 POSITION.region：MPII 视频帧里的 annorect 实测只框到头
    # （035113781.jpg 的 box 是 85×120 的头框，身体占满整幅），拿它算九宫格
    # 是错的。POSITION 只由 COCO 提供（那里是全身边框）。
    for row in picked[:limit]:
        yield Sample(sample_id="mpii:" + row["name"], dataset="mpii",
                     frames=[row["path"]], gt=dict(row["gt"]),
                     quality=dict(row["quality"]),
                     meta={"n_persons": row["gt"]["RELATION.person_count"]})


__all__ = ["iter_samples"]
