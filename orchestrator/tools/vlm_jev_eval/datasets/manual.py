"""人工抽检集：补公开数据集**给不出真值**的槽位。

    ATTENTION.gaze / ENV.scene / ACTION.type / BEHAVIOR.posture / EMOTION.visual

流程：

    # 1) 抽帧（在各数据集已下载解包后）
    python -m orchestrator.tools.vlm_jev_eval.datasets.manual \
        --data /data/.../vlm_jev_data --pick 60

    # 2) 人工逐帧看 manual/frames/*.jpg，填 manual/manual_labels.csv
    #    留空的格子 = 该帧不评该槽位（看不清就别硬标）

CSV 列：``frame,ATTENTION.gaze,ENV.scene,ACTION.type,BEHAVIOR.posture,EMOTION.visual``
值必须是 ``mapping.SLOT_ENUMS`` 里的枚举；写错会在加载时报出来。
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import shutil
import sys
from typing import Iterator, List

from . import Sample
from ..mapping import MANUAL_SLOTS, SLOT_ENUMS

HEADER = ["frame", *MANUAL_SLOTS]


def _candidates(root: str) -> List[List[str]]:
    """按来源分组列候选帧。

    * COCO —— 完整生活场景，最适合 gaze / scene / action / emotion；
    * WIDER —— 用 ``.crops``（人脸近景）而不是原图：原图是远景群像，看不清
      眼神。裁剪由 ``widerface._crop`` 生成，跑过一次 WIDER loader 就有。

    ADE20K 不进人工集：它的场景类型已有 ``sceneCategories.txt`` 的官方标签，
    不需要人再标一遍。
    """
    groups = []
    pats = [
        os.path.join(root, "coco_val2017", "val2017", "*.jpg"),
        os.path.join(root, "wider_face", ".crops", "*.jpg"),
    ]
    for p in pats:
        hits = sorted(glob.glob(p))
        groups.append(hits)
    return groups


def pick(root: str, n: int = 60, seed: int = 7) -> str:
    out_dir = os.path.join(root, "manual", "frames")
    os.makedirs(out_dir, exist_ok=True)
    groups = _candidates(root)
    if not any(groups):
        raise SystemExit("没有候选帧：先下载并解包 COCO / ADE20K / WIDER")
    # 60% COCO（场景丰富）、40% WIDER 人脸裁剪（评 gaze 最可靠）
    weights = [0.6, 0.4]
    rng = random.Random(seed)
    picked: List[str] = []
    for hits, w in zip(groups, weights):
        if not hits:
            continue
        k = max(1, int(n * w))
        picked.extend(rng.sample(hits, min(k, len(hits))))
    if not picked:
        raise SystemExit("候选帧为空")
    rng.shuffle(picked)
    picked = picked[:n]

    rows = []
    for i, src in enumerate(picked):
        name = f"m{i:03d}_" + os.path.basename(src)
        dst = os.path.join(out_dir, name)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        rows.append({"frame": name, **{s: "" for s in MANUAL_SLOTS}})

    csv_path = os.path.join(root, "manual", "manual_labels.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=HEADER)
        wr.writeheader()
        wr.writerows(rows)
    print(f"抽了 {len(rows)} 帧 → {out_dir}")
    print(f"标签模板 → {csv_path}")
    return csv_path


def iter_samples(root: str, limit: int = 0, seed: int = 0,
                 **_kw) -> Iterator[Sample]:
    csv_path = os.path.join(root, "manual", "manual_labels.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"缺少 {csv_path}；先跑 manual --pick 再人工标注")
    frames_dir = os.path.join(root, "manual", "frames")
    n = 0
    with open(csv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("frame") or "").strip()
            if not name:
                continue
            path = os.path.join(frames_dir, name)
            if not os.path.exists(path):
                print(f"[manual] 缺帧 {name}", file=sys.stderr)
                continue
            gt, quality = {}, {}
            bad = False
            for slot in MANUAL_SLOTS:
                val = (row.get(slot) or "").strip()
                if not val:
                    continue
                if val not in SLOT_ENUMS[slot]:
                    print(f"[manual] {name} 的 {slot}={val!r} 不是合法枚举",
                          file=sys.stderr)
                    bad = True
                    continue
                gt[slot] = val
                quality[slot] = "manual"
            if bad or not gt:
                continue
            yield Sample(sample_id="manual:" + name, dataset="manual",
                         frames=[path], gt=gt, quality=quality)
            n += 1
            if limit and n >= limit:
                break


def main() -> int:
    ap = argparse.ArgumentParser(description="人工抽检集抽帧")
    ap.add_argument("--data", required=True, help="vlm_jev_data 根目录")
    ap.add_argument("--pick", type=int, default=60, help="抽多少帧")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    pick(args.data, args.pick, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["iter_samples", "pick"]
