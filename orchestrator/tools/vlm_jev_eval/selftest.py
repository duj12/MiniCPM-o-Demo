"""两臂冒烟：给一张图，各跑一次 A / B，打印枚举化结果。

    python -m orchestrator.tools.vlm_jev_eval.selftest --image /path/a.jpg
    python -m orchestrator.tools.vlm_jev_eval.selftest \
        --image f0.jpg --image f1.jpg --seconds 2

用途：下载还没跑完、或数据集 loader 有疑点时，先确认
「Omni WS + state head + 解析 + 映射」这条链是通的。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from .arms import Worker
from .datasets import Sample
from .mapping import e2_to_preds, omni_text_to_preds
from ...omni.describe import parse_state

DEFAULT_URL_OMNI = "wss://127.0.0.1:8006/v1/realtime?mode=video"
DEFAULT_URL_STATE = "http://127.0.0.1:22520"


async def run(args) -> int:
    frames = args.image
    missing = [f for f in frames if not os.path.exists(f)]
    if missing:
        print(f"图片不存在: {missing}", file=sys.stderr)
        return 2
    s = Sample(sample_id="selftest", dataset="selftest", frames=frames,
               gt={}, quality={}, meta={})
    w = Worker(args.omni_url, args.state_url, reconnect_every=0)
    await w.open()
    try:
        a = await w.run_a(s)
        b = await w.run_b(s)
    finally:
        await w.close()

    a_text = parse_state(a["text"])
    print(f"\n=== A（Omni 8 键） {a['ms']}ms ===")
    print(a["text"] or "(空)")
    print("→ 枚举:", json.dumps(omni_text_to_preds(a_text),
                                ensure_ascii=False, sort_keys=True))

    b_text = parse_state(b["text"])
    print(f"\n=== B（Omni 两行 + OneJev） {b['ms']}ms ===")
    print(b["text"] or "(空)")
    print("E2:", json.dumps(b.get("e2") or {}, ensure_ascii=False)[:1200])
    print("→ 枚举:", json.dumps(e2_to_preds(b.get("e2") or {}, b_text),
                                ensure_ascii=False, sort_keys=True))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", action="append", required=True,
                    help="可重复；给两张就是双帧窗口")
    ap.add_argument("--omni-url", default=DEFAULT_URL_OMNI)
    ap.add_argument("--state-url", default=DEFAULT_URL_STATE)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
