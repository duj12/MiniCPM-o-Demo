"""ADE20K 2016 val：``ENV.objects``（150 类分割面积占比）+ 光照。

ADE20K 的室内物体类别比 COCO 全得多（墙、地面、柜子、窗帘、隔板、门、窗…），
所以它补的是 **ENV.objects 的室内词表**，不评场景类型
（challenge 包里没有逐图场景标签，见 report 的限制）。

分割 png 的像素值 = 类别 idx（0 = 未标注），1~150 对应
``objectInfo150.txt`` 里的名字。物体判为在场所需面积占比 ≥ ``MIN_SHARE``
（1%），避免把墙角一个小杯子算成"杯子在场"。
"""
from __future__ import annotations

import os
import re
import random
from typing import Any, Dict, Iterator, List

from . import Sample, ensure_extracted, lighting_from_luma, mean_luma, require
from ..mapping import ADE20K_OBJECTS, ADE20K_SCENE

MIN_SHARE = 0.01

#: 真实格式是制表符分隔的表头：
#:     Idx  Ratio  Train  Val  Name
#:     1    0.1576 11664  1172 wall
#: （早期有个 ``Idx: 1 | Name: wall`` 的变体，两种都认。）
_INFO_RE = re.compile(r"Idx:\s*(\d+)\s*\|\s*Name:\s*([^|]+)")


def _synonyms(name: str) -> List[str]:
    """``building, edifice`` → ``["building", "edifice"]``。"""
    return [part.strip().lower() for part in name.split(",") if part.strip()]


def _scene_map(path: str) -> Dict[str, str]:
    """``sceneCategories.txt`` → ``{stem: scene_category}``。"""
    out: Dict[str, str] = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def _class_names(info_path: str) -> Dict[int, List[str]]:
    """``{idx: [同义词...]}``。"""
    out: Dict[int, List[str]] = {}
    with open(info_path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\n")
            m = _INFO_RE.search(line)
            if m:
                out[int(m.group(1))] = _synonyms(m.group(2))
                continue
            parts = [p.strip() for p in re.split(r"\t+|\s{2,}", line) if p.strip()]
            if len(parts) < 5 or not parts[0].isdigit():
                continue
            out[int(parts[0])] = _synonyms(parts[-1])
    return out


def iter_samples(root: str, limit: int = 400, seed: int = 0,
                 **_kw: Any) -> Iterator[Sample]:
    base = os.path.join(root, "ade20k")
    zpath = require(os.path.join(base, "ADEChallengeData2016.zip"), "ADE20K")
    ensure_extracted(zpath, ".ade20k.ok")
    data = os.path.join(base, "ADEChallengeData2016")
    img_dir = os.path.join(data, "images", "validation")
    ann_dir = os.path.join(data, "annotations", "validation")
    names = _class_names(os.path.join(data, "objectInfo150.txt"))
    if not names:
        raise RuntimeError("objectInfo150.txt 解析为空，ADE20K 解包不完整？")
    scenes = _scene_map(os.path.join(data, "sceneCategories.txt"))

    # 我们的词表 → ADE20K 类 idx 列表（类名可能带同义词，任一命中即可）
    vocab_idx: Dict[str, List[int]] = {}
    for eng, ade_names in ADE20K_OBJECTS.items():
        want = set(ade_names)
        idx = [i for i, syns in names.items() if want & set(syns)]
        if idx:
            vocab_idx[eng] = idx
    if not vocab_idx:
        raise RuntimeError(
            "ADE20K 词表一个类都没匹配上；检查 objectInfo150.txt 的类名")

    stems = sorted(f[:-4] for f in os.listdir(ann_dir) if f.endswith(".png"))
    rng = random.Random(seed)
    rng.shuffle(stems)

    import cv2
    import numpy as np

    yielded = 0
    for stem in stems:
        if yielded >= limit:
            break
        img = os.path.join(img_dir, stem + ".jpg")
        seg = os.path.join(ann_dir, stem + ".png")
        if not (os.path.exists(img) and os.path.exists(seg)):
            continue
        mask = cv2.imread(seg, cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        total = float(mask.size)
        present = []
        for eng, idx in vocab_idx.items():
            share = sum(float(np.count_nonzero(mask == i)) for i in idx) / total
            if share >= MIN_SHARE:
                present.append(eng)
        scene_cat = scenes.get(stem, "")
        scene = ADE20K_SCENE.get(scene_cat)
        if not present and not scene:
            continue   # 物体与场景都没有可用真值 ⇒ 跳过
        gt: Dict[str, Any] = {}
        quality: Dict[str, str] = {}
        if present:
            gt["ENV.objects"] = sorted(present)
            quality["ENV.objects"] = "auto"
        if scene:
            gt["ENV.scene"] = scene
            quality["ENV.scene"] = "auto"
        luma = mean_luma(img)
        lit = lighting_from_luma(luma)
        if lit:
            gt["ENV.lighting"] = lit
            quality["ENV.lighting"] = "auto"
        yield Sample(sample_id=f"ade20k:{stem}", dataset="ade20k",
                     frames=[img], gt=gt, quality=quality,
                     meta={"luma": luma})
        yielded += 1


__all__ = ["iter_samples"]
