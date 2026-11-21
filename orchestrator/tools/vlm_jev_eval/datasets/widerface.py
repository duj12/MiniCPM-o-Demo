"""WIDER FACE val：``ATTENTION.orientation``（粗二值）+ ``ENV.lighting``（粗二值）。

WIDER FACE 的标注行：

    x1 y1 w h blur expression illumination invalid occlusion pose

* ``pose``：**0 = typical（正脸），1 = atypical（非正脸）** ⇒ 只能评
  「**是否正对镜头**」。别按字面把 1 当"frontal"：1 是 atypical。
  真值是二值的 ``facing_camera`` / ``not_facing_camera``，比 schema 的
  5 档粗得多；预测侧用 ``facing_camera_binary`` 折叠，报告里注明。
* ``illumination``：0 = normal，1 = exaggerated（强光/逆光）⇒ 与 schema 的
  ``normal`` / ``bright`` 粗对应。
* 跳过 ``invalid=1``、``blur=2``、``occlusion=2`` 和各边 < 40 px 的小脸
  （这种尺寸下姿态标注本身不可信）。
"""
from __future__ import annotations

import os
import random
from typing import Any, Dict, Iterator, List, Tuple

from . import Sample, ensure_extracted, require
from ..mapping import facing_camera_binary  # noqa: F401  （文档指向）

MIN_FACE_PX = 40


def _crop(path: str, box: Tuple[int, ...], out_dir: str,
          margin: float = 1.0) -> str:
    """按人脸框裁一块（四周各留 ``margin`` 倍边长），返回缓存路径。

    WIDER val 大量是远景群像，被评的那张脸常常只占画面 5% —— 直接整图喂
    模型测的是"能不能在人群里定位小脸"，不是"朝向"。裁到脸附近、留足够
    上下文，两臂看的是同一块。
    """
    import cv2
    x, y, w, h = box
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return path
    ih, iw = img.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(iw, x + w + mx), min(ih, y + h + my)
    if x2 - x1 < 64 or y2 - y1 < 64:
        return path
    os.makedirs(out_dir, exist_ok=True)
    stem = path.replace(os.sep, "_").replace("/", "_")
    dst = os.path.join(out_dir, stem + ".jpg")
    if not os.path.exists(dst):
        cv2.imwrite(dst, img[y1:y2, x1:x2],
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dst


def _read_gt(path: str) -> Dict[str, List[Tuple[int, ...]]]:
    """``{相对路径: [(x,y,w,h,blur,expr,illum,invalid,occl,pose), ...]}``。"""
    out: Dict[str, List[Tuple[int, ...]]] = {}
    with open(path, encoding="utf-8", errors="ignore") as fh:
        lines = [ln.strip() for ln in fh]
    i = 0
    while i < len(lines):
        name = lines[i]
        i += 1
        if not name:
            continue
        if i >= len(lines):
            break
        try:
            n = int(lines[i])
        except ValueError:
            continue
        i += 1
        rows = []
        for _ in range(n):
            if i >= len(lines):
                break
            parts = lines[i].split()
            i += 1
            if len(parts) < 10:
                continue
            rows.append(tuple(int(float(p)) for p in parts[:10]))
        out[name] = rows
    return out


def iter_samples(root: str, limit: int = 400, seed: int = 0,
                 **_kw: Any) -> Iterator[Sample]:
    base = os.path.join(root, "wider_face")
    full = os.path.join(base, "full")
    val_zip = require(os.path.join(full, "data", "WIDER_val.zip"), "WIDER val 图")
    spl_zip = require(os.path.join(full, "data", "wider_face_split.zip"),
                      "WIDER 标注")
    ensure_extracted(val_zip, ".wider_val.ok")
    ensure_extracted(spl_zip, ".wider_split.ok")
    # ensure_extracted 把 zip 解到 archive 同目录（= full/data/）
    data_dir = os.path.join(full, "data")
    img_root = os.path.join(data_dir, "WIDER_val", "images")
    gt_file = os.path.join(data_dir, "wider_face_split",
                           "wider_face_val_bbx_gt.txt")
    gt = _read_gt(gt_file)

    frontal: List[Tuple[str, Tuple[int, ...]]] = []
    typical: List[Tuple[str, Tuple[int, ...]]] = []
    for name, rows in gt.items():
        path = os.path.join(img_root, name)
        if not os.path.exists(path):
            continue
        valid = [r for r in rows
                 if r[7] == 0 and r[4] != 2 and r[8] != 2
                 and r[2] >= MIN_FACE_PX and r[3] >= MIN_FACE_PX]
        if not valid:
            continue
        big = max(valid, key=lambda r: r[2] * r[3])
        # pose: 0 = typical（正脸），1 = atypical（非正脸）
        (frontal if big[9] == 0 else typical).append((path, big))

    rng = random.Random(seed)
    rng.shuffle(frontal)
    rng.shuffle(typical)
    half = limit // 2
    picked = ([(p, r, "facing_camera") for p, r in frontal[:half]]
              + [(p, r, "not_facing_camera") for p, r in typical[:limit - half]])
    rng.shuffle(picked)

    crop_dir = os.path.join(base, ".crops")
    for path, row, orient in picked:
        x, y, w, h, _blur, _expr, illum, _inv, _occl, _pose = row
        frame = _crop(path, (x, y, w, h), crop_dir)
        gt_slots: Dict[str, Any] = {
            "ATTENTION.orientation": orient,
            "ENV.lighting": "normal" if illum == 0 else "bright",
        }
        rel = os.path.relpath(path, img_root)
        yield Sample(
            sample_id="wider:" + rel.replace(os.sep, "/"),
            dataset="wider", frames=[frame], gt=gt_slots,
            quality={"ATTENTION.orientation": "coarse_binary",
                     "ENV.lighting": "coarse_binary"},
            meta={"face_box": [x, y, w, h], "src": path,
                  "binary": {"ATTENTION.orientation": "facing_camera"}},
        )


__all__ = ["iter_samples"]
