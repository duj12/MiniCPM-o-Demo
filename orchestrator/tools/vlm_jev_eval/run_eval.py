"""主驱动：逐样本跑 A / B 两臂，落 ``predictions.jsonl`` + ``metrics.json``。

    python -m orchestrator.tools.vlm_jev_eval.run_eval \
        --data /data/megastore/Projects/DuJing/vlm_jev_data \
        --datasets coco,ade20k,wider,mpii,merci \
        --workers 3 --out /data/.../vlm_jev_eval

输出目录：

    <out>/manifest.jsonl      每个样本一行（含 GT 与 GT 质量）
    <out>/predictions.jsonl   每个 (样本, 臂) 一行（含原文、E2、耗时）
    <out>/metrics/metrics.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any, Dict, List

from . import metrics as metrics_mod
from .arms import Worker
from .datasets import DATASETS, Sample, iter_samples
from .mapping import (NUMERIC_SLOTS, PRED_MISSING, SET_SLOTS,
                      e2_to_preds, omni_text_to_preds)
from ...omni.describe import parse_state

DEFAULT_URL_OMNI = "wss://127.0.0.1:8006/v1/realtime?mode=video"
DEFAULT_URL_STATE = "http://127.0.0.1:22520"


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="八字段多数据集评测")
    ap.add_argument("--data", required=True, help="vlm_jev_data 根目录")
    ap.add_argument("--datasets", default="coco,ade20k,wider,mpii,merci")
    ap.add_argument("--limit-per-dataset", type=int, default=0,
                    help="每个数据集的样本上限（0 = 各数据集默认值）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--reconnect-every", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--omni-url", default=DEFAULT_URL_OMNI)
    ap.add_argument("--state-url", default=DEFAULT_URL_STATE)
    ap.add_argument("--merci-split", default="all", choices=("all", "test"))
    ap.add_argument("--merci-windows", type=int, default=1)
    ap.add_argument("--arms", default="A,B", help="A,B 的子集")
    ap.add_argument("--state-slots", default="",
                    help="传给 state head 的槽位白名单（空 = 全套，复刻 "
                         "ORCH_STATE_SLOTS 时填 attn.gaze,beh.activity,...）")
    ap.add_argument("--no-metrics", action="store_true")
    return ap.parse_args()


def _collect(args) -> List[Sample]:
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    bad = [n for n in names if n not in DATASETS]
    if bad:
        raise SystemExit(f"未知数据集 {bad}；可选 {DATASETS}")
    samples: List[Sample] = []
    for name in names:
        t0 = time.time()
        kw: Dict[str, Any] = {}
        if name == "merci":
            kw = {"split": args.merci_split, "windows": args.merci_windows}
        got = list(iter_samples(name, args.data,
                                limit=args.limit_per_dataset, seed=args.seed,
                                **kw))
        samples.extend(got)
        print(f"[collect] {name}: {len(got)} 条，{time.time()-t0:.1f}s",
              flush=True)
    return samples


def _pred_rows(sample: Sample, arm: str, preds: Dict[str, Any]) -> List[Dict[str, Any]]:
    binary = (sample.meta or {}).get("binary") or {}
    rows = []
    for slot, gt in sample.gt.items():
        rows.append({
            "arm": arm, "dataset": sample.dataset, "sample_id": sample.sample_id,
            "slot": slot, "gt": gt,
            "pred": preds.get(slot, PRED_MISSING),
            "quality": sample.quality.get(slot),
            "binary_positive": binary.get(slot),
        })
    return rows


async def main_async(args) -> int:
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "metrics"), exist_ok=True)
    pred_path = os.path.join(args.out, "predictions.jsonl")
    man_path = os.path.join(args.out, "manifest.jsonl")

    samples = _collect(args)
    if not samples:
        print("没有样本", file=sys.stderr)
        return 2

    with open(man_path, "w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s.row(), ensure_ascii=False) + "\n")

    q: asyncio.Queue = asyncio.Queue()
    for s in samples:
        q.put_nowait(s)

    pred_fh = open(pred_path, "w", encoding="utf-8")
    write_lock = asyncio.Lock()
    all_rows: List[Dict[str, Any]] = []
    done = {"n": 0}
    t_start = time.time()

    async def _emit(data: Dict[str, Any]) -> None:
        rows = data.pop("_rows")
        line = json.dumps(data, ensure_ascii=False)
        async with write_lock:
            pred_fh.write(line + "\n")
            all_rows.extend(rows)

    async def worker(idx: int) -> None:
        slots = [s.strip() for s in args.state_slots.split(",") if s.strip()]
        w = Worker(args.omni_url, args.state_url, args.reconnect_every,
                   state_slots=slots)
        await w.open()
        try:
            while True:
                try:
                    sample = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                a_res = b_res = None
                try:
                    if "A" in arms:
                        a_res = await w.run_a(sample)
                        a_text = parse_state(a_res["text"])
                        preds_a = omni_text_to_preds(a_text)
                        await _emit({
                            "arm": "A", "dataset": sample.dataset,
                            "sample_id": sample.sample_id,
                            "text": a_res["text"], "parsed": a_text,
                            "ms": a_res["ms"],
                            "_rows": _pred_rows(sample, "A", preds_a),
                        })
                    if "B" in arms:
                        b_res = await w.run_b(sample)
                        b_text = parse_state(b_res["text"])
                        preds_b = e2_to_preds(b_res["e2"], b_text)
                        await _emit({
                            "arm": "B", "dataset": sample.dataset,
                            "sample_id": sample.sample_id,
                            "text": b_res["text"], "e2": b_res["e2"],
                            "ms": b_res["ms"],
                            "_rows": _pred_rows(sample, "B", preds_b),
                        })
                except Exception as exc:  # noqa: BLE001
                    print(f"[w{idx}] {sample.sample_id} 失败: {exc}",
                          file=sys.stderr)
                finally:
                    done["n"] += 1
                    if done["n"] % 20 == 0:
                        el = time.time() - t_start
                        print(f"[{done['n']}/{len(samples)}] "
                              f"{el:.0f}s（{el/max(done['n'],1):.2f}s/条）",
                              flush=True)
                    await w.maybe_reconnect()
        finally:
            await w.close()

    workers = [asyncio.create_task(worker(i)) for i in range(max(1, args.workers))]
    try:
        await asyncio.gather(*workers)
    finally:
        pred_fh.close()

    print(f"\n完成 {done['n']} 条样本，总耗时 {time.time()-t_start:.0f}s")

    if not args.no_metrics:
        met = metrics_mod.evaluate(all_rows)
        met["_delta"] = metrics_mod.delta_table(met)
        met["_meta"] = {"n_samples": len(samples), "arms": arms,
                        "datasets": args.datasets,
                        "workers": args.workers,
                        "merci_split": args.merci_split,
                        "merci_windows": args.merci_windows,
                        "state_slots": args.state_slots or "all"}
        mp = os.path.join(args.out, "metrics", "metrics.json")
        with open(mp, "w", encoding="utf-8") as fh:
            json.dump(met, fh, ensure_ascii=False, indent=2)
        print(f"指标 → {mp}")
    return 0


def main() -> int:
    return asyncio.run(main_async(_parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
