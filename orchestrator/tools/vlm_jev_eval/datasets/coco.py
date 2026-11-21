"""COCO val2017：POSITION.region / RELATION.person_count / ENV.objects /
BEHAVIOR.posture / ENV.lighting。

真值来源：
* ``instances_val2017.json`` —— person 实例框（``iscrowd=0`` 且面积 ≥ 画幅 1%）
  ⇒ 人数；最大人物框中心 ⇒ 九宫格；80 类在场 ⇒ 物体集合。
* ``person_keypoints_val2017.json`` —— 最大人物对应的 17 关节 ⇒ 站/坐/躺。
* 平均亮度 ⇒ 光照三档（**自动 GT**，非人工）。

口径：POSITION 只对「画面中最大的那个人」评分（多人远景不评），
所以人数 ≥1 的图都可评 POSITION，但报告里会标注该规则。
"""
from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, Iterator, List, Optional

from . import (Sample, ensure_extracted, lighting_from_luma, mean_luma,
               posture_from_joints, region_from_box, require)
from ..mapping import OBJECT_VOCAB

KP_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle"]

#: 面积低于画幅 1% 的 person 不计入人数（COCO 背景里有大量几十像素的人）。
MIN_AREA_FRAC = 0.01


def _iou(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _joints(kp_ann: Dict[str, Any]) -> Dict[str, Any]:
    arr = kp_ann.get("keypoints") or []
    out = {}
    for i, name in enumerate(KP_NAMES):
        off = i * 3
        if off + 2 < len(arr):
            out[name] = (arr[off], arr[off + 1], arr[off + 2])
    return out


def iter_samples(root: str, limit: int = 500, seed: int = 0,
                 **_kw: Any) -> Iterator[Sample]:
    base = os.path.join(root, "coco_val2017")
    img_zip = require(os.path.join(base, "val2017.zip"), "COCO 图片")
    ann_zip = require(os.path.join(base, "annotations_trainval2017.zip"),
                      "COCO 标注")
    ensure_extracted(img_zip, ".val2017.ok")
    ensure_extracted(ann_zip, ".annotations.ok")
    img_dir = os.path.join(base, "val2017")
    ann_dir = os.path.join(base, "annotations")

    with open(os.path.join(ann_dir, "instances_val2017.json")) as fh:
        inst = json.load(fh)
    images = {im["id"]: im for im in inst["images"]}
    cats = {c["id"]: c["name"] for c in inst["categories"]}

    persons: Dict[int, List[Dict[str, Any]]] = {}
    objs: Dict[int, set] = {}
    for ann in inst["annotations"]:
        iid = ann["image_id"]
        name = cats.get(ann["category_id"], "")
        if name == "person" and not ann.get("iscrowd"):
            persons.setdefault(iid, []).append(ann)
        if not ann.get("iscrowd"):
            objs.setdefault(iid, set()).add(name)

    with open(os.path.join(ann_dir, "person_keypoints_val2017.json")) as fh:
        kps = json.load(fh)
    kp_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in kps["annotations"]:
        if not ann.get("iscrowd") and ann.get("keypoints"):
            kp_by_img.setdefault(ann["image_id"], []).append(ann)

    cand: List[Dict[str, Any]] = []
    for iid, plist in persons.items():
        im = images.get(iid)
        if im is None:
            continue
        w, h = float(im["width"]), float(im["height"])
        keep = [p for p in plist
                if p["bbox"][2] * p["bbox"][3] >= MIN_AREA_FRAC * w * h]
        if not keep:
            continue
        cand.append({"iid": iid, "im": im, "persons": keep, "w": w, "h": h})

    # 分层：1 人 60% / 2 人 25% / ≥3 人 15%（多人是很稀的，要加权抽）
    buckets = {"1": [], "2": [], "3+": []}
    for c in cand:
        n = len(c["persons"])
        buckets["1" if n == 1 else ("2" if n == 2 else "3+")].append(c)
    rng = random.Random(seed)
    for b in buckets.values():
        rng.shuffle(b)
    quota = {"1": int(limit * 0.6), "2": int(limit * 0.25)}
    quota["3+"] = limit - quota["1"] - quota["2"]
    picked: List[Dict[str, Any]] = []
    for key in ("1", "2", "3+"):
        picked.extend(buckets[key][:max(0, quota[key])])
        # 某桶不够就用其它桶补齐
    if len(picked) < limit:
        rest = [c for key in buckets for c in buckets[key][quota[key]:]]
        rng.shuffle(rest)
        picked.extend(rest[:limit - len(picked)])

    for c in picked[:limit]:
        im = c["im"]
        path = os.path.join(img_dir, im["file_name"])
        if not os.path.exists(path):
            continue
        big = max(c["persons"], key=lambda p: p["bbox"][2] * p["bbox"][3])
        x, y, bw, bh = big["bbox"]
        gt: Dict[str, Any] = {
            "RELATION.person_count": len(c["persons"]),
            "POSITION.region": region_from_box(x, y, x + bw, y + bh,
                                               c["w"], c["h"]),
            # person 不计入 ENV.objects：两臂都把"人"写在 FEATURE/RELATION 行，
            # ENV 行结构上不会出现 —— 留下它等于给两臂各判一个必错的 FN。
            "ENV.objects": sorted((objs.get(c["iid"], set())
                                   & set(OBJECT_VOCAB)) - {"person"}),
        }
        quality = {"RELATION.person_count": "exact",
                   "POSITION.region": "exact", "ENV.objects": "exact"}
        luma = mean_luma(path)
        lit = lighting_from_luma(luma)
        if lit:
            gt["ENV.lighting"] = lit
            quality["ENV.lighting"] = "auto"

        # 17 关节：找与最大人物框 IoU 最高的关键点标注
        best, best_iou = None, 0.0
        for kp in kp_by_img.get(c["iid"], []):
            i = _iou(big["bbox"], kp["bbox"])
            if i > best_iou:
                best, best_iou = kp, i
        if best is not None and best_iou >= 0.5:
            posture = posture_from_joints(_joints(best))
            if posture:
                gt["BEHAVIOR.posture"] = posture
                quality["BEHAVIOR.posture"] = "auto"

        yield Sample(
            sample_id=f"coco:{im['id']}", dataset="coco", frames=[path],
            gt=gt, quality=quality,
            meta={"file_name": im["file_name"], "luma": luma,
                  "n_persons_visible": len(c["persons"])},
        )


__all__ = ["iter_samples"]
