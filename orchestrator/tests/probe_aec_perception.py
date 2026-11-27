#!/usr/bin/env python3
"""P0 探针：AEC 服务的 ``enable_perception`` / ``get_perception_state``。

回答两件事（改动一上线前必须先有数据）：

  1. **服务端支持吗**：hello 带 ``enable_perception`` 是否被接受；老服务会回
     ``unsupported_pipeline`` 或直接关连接 —— ``AecClient.connect()`` 会自动
     降级重连，本脚本打印实际生效值。
  2. **感知算在哪一路信号上**：合成近端 = 语音(0.25 幅度) + 白噪(0.01 幅度)，
     真值 SNR ≈ 28dB。若返回的 ``snr_db`` 与逐窗真值接近 ⇒ 算在**原始近端**
     上（改动一有质变）；若远高于真值（>40dB）⇒ 算在 SE 之后（改动一只是
     换个来源，只上 shadow）。

另外验证：查询窗口与 300ms 缓存的关系、``status`` 语义、``noise.burst``
能否检出人为插入的敲击声、以及单次查询延迟。

用法::

    python -m orchestrator.tests.probe_aec_perception --seconds 8
    python -m orchestrator.tests.probe_aec_perception --url ws://... --seconds 8 --burst-at 3.0
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from orchestrator.aec.client import AecClient  # noqa: E402

SR = 16000
CHUNK = 1600            # 100ms
GUARD_MS = 400          # 300ms 批次 + 推理余量
WIN_MS = 300
NOISE_AMP = 0.01
SPEECH_AMP = 0.25

DEFAULT_URL = "ws://192.168.88.253:30255/ws/asr_frontend"


@dataclass
class Win:
    start_ms: int
    end_ms: int
    truth_snr: float
    snr_db: Optional[float]
    burst: Optional[dict]
    latency_ms: float
    floor: Optional[float] = None
    calibrated: Optional[bool] = None


@dataclass
class Result:
    url: str
    perception_requested: bool = True
    perception_enabled: bool = False
    samples_recv: int = 0
    wins: List[Win] = field(default_factory=list)
    failures: int = 0
    errors: List[str] = field(default_factory=list)


def synth(seconds: float, burst_at: Optional[float], seed: int = 0,
          pattern: str = "talk"):
    """返回 (near, speech, noise, click_ms)，供逐窗算真值 SNR。

    ``pattern``：
      * ``talk`` —— 连续说话（没有静音段）；
      * ``vad``  —— 2s 静音 / 2s 说话交替。多数噪声底估计器需要**静音段**
        才能标定，``talk`` 下 ``snr_db`` 一直是 None。
    """
    n = int(seconds * SR)
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / SR
    # 与 probe_aec.py 同一条合成语音（低频扫频），保证是"有内容的近端"
    speech = SPEECH_AMP * np.sin(
        2 * np.pi * (200 + 300 * np.sin(2 * np.pi * 0.3 * t)) * t)
    if pattern == "vad":
        gate = np.zeros(n)
        for k in range(0, n, int(2.0 * SR)):
            if (k // int(2.0 * SR)) % 2 == 1:        # 第 1、3、5… 段说话
                gate[k:k + int(2.0 * SR)] = 1.0
        speech = speech * gate
    noise = NOISE_AMP * rng.standard_normal(n)
    near = (speech + noise)
    click_ms = None
    if burst_at is not None:
        # 5 个冲击脉冲，每个 2ms —— 典型突发噪声
        click_ms = int(burst_at * 1000)
        i0 = int(burst_at * SR)
        for k in range(5):
            a = i0 + k * int(0.02 * SR)
            m = min(int(0.002 * SR), n - a)
            if m > 0:
                near[a:a + m] += 0.6 * np.hanning(m)
    return (near.astype(np.float32), speech, noise, click_ms)


def win_truth(start_ms: int, end_ms: int, speech: np.ndarray,
              noise: np.ndarray) -> float:
    a, b = int(start_ms * SR / 1000), int(end_ms * SR / 1000)
    ps = float(np.mean(speech[a:b] ** 2)) + 1e-16
    pn = float(np.mean(noise[a:b] ** 2)) + 1e-16
    return 10 * np.log10(ps / pn)


def _burst_of(state: dict) -> Optional[dict]:
    noise = state.get("noise")
    if not isinstance(noise, dict):
        return None
    b = noise.get("burst")
    return b if isinstance(b, dict) else None


async def run_probe(url: str, seconds: float, burst_at: Optional[float],
                    verbose: bool, pattern: str) -> Result:
    res = Result(url=url)
    aec = AecClient(url, connection_id="probe-perc", enable_perception=True)
    await aec.connect()
    res.perception_enabled = aec.perception_enabled
    print(f"[hello] perception 请求={res.perception_requested} "
          f"生效={res.perception_enabled}")
    if not res.perception_enabled:
        print("[!] 服务端不接受 enable_perception —— 改动一只能保持 off/shadow")

    def on_audio(seg) -> None:               # ⚠️ 必须同步：recv_loop 直接调用
        res.samples_recv += int(np.asarray(seg).size)

    recv_task = asyncio.create_task(aec.recv_loop(on_audio))

    near, speech, noise, click_ms = synth(seconds, burst_at, pattern=pattern)
    n_chunks = len(near) // CHUNK
    print(f"[synth] pattern={pattern} {seconds:.1f}s  "
          f"真值 SNR(首段)={win_truth(0, 900, speech, noise):.1f}dB"
          f"  burst_at={click_ms}ms")

    cursor = 0
    t_start = time.perf_counter()
    for i in range(n_chunks):
        blk = near[i * CHUNK:(i + 1) * CHUNK][None, :]
        await aec.push(blk, np.zeros_like(blk))
        # 实时节奏
        target = t_start + (i + 1) * (CHUNK / SR)
        delay = target - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        avail = aec.sent_ms - GUARD_MS
        while cursor + WIN_MS <= avail:
            t0 = time.perf_counter()
            st = await aec.query_perception(cursor, cursor + WIN_MS, timeout=2.0)
            lat = (time.perf_counter() - t0) * 1000
            if st is None:
                res.failures += 1
                if verbose:
                    print(f"[{cursor}-{cursor+WIN_MS}] status != ok / None（{lat:.0f}ms）")
                break                     # 下一拍再试，游标不推进
            nz = st.get("noise") if isinstance(st.get("noise"), dict) else {}
            w = Win(cursor, cursor + WIN_MS,
                    win_truth(cursor, cursor + WIN_MS, speech, noise),
                    float(st.get("snr_db")) if st.get("snr_db") is not None else None,
                    _burst_of(st), lat,
                    floor=nz.get("floor_dbfs"), calibrated=nz.get("calibrated"))
            if not w.burst:
                bs = "-"
            else:
                bs = ("IN" if w.burst.get("detected") else "out") + \
                     f"/{w.burst.get('type')}/p={w.burst.get('prob')}"
            res.wins.append(w)
            print(f"[{w.start_ms:5d}-{w.end_ms:5d}] snr={w.snr_db} "
                  f"真值={w.truth_snr:6.1f} floor={w.floor} "
                  f"cal={w.calibrated} burst={bs}  {lat:.0f}ms")
            cursor += WIN_MS

    # 计划里点名的四条语义查询（含越界/缓存末尾）
    out_ms = aec.sent_ms
    print("\n[语义查询]")
    for (a, b) in ((0, 300), (300, 600), (0, 900),
                   (max(0, out_ms - GUARD_MS), out_ms),
                   (max(0, out_ms - 100), out_ms),      # 起点可能已到缓存末尾
                   (0, out_ms + 5000),                  # 终点越界（应静默截断）
                   # —— 缓存到底有多长？逐级往前探（起点落到缓存外会返回 error）
                   (max(0, out_ms - 2000), max(0, out_ms - 1700)),
                   (max(0, out_ms - 5000), max(0, out_ms - 4700)),
                   (max(0, out_ms - 15000), max(0, out_ms - 14700))):
        t0 = time.perf_counter()
        st = await aec.query_perception(a, b, timeout=2.0)
        lat = (time.perf_counter() - t0) * 1000
        print(f"  [{a}-{b}] -> {'None' if st is None else st}  ({lat:.0f}ms)")

    ok = await aec.drain(timeout=10.0)
    print(f"[drain] stream_end={ok}")
    await aec.close()
    try:
        await asyncio.wait_for(recv_task, timeout=5)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        recv_task.cancel()
    return res


def summarize(res: Result) -> str:
    lines = ["=" * 70]
    lines.append(f"AEC 感知探针  url={res.url}")
    lines.append(f"  perception 生效 = {res.perception_enabled}")
    lines.append(f"  收到音频样本    = {res.samples_recv} "
                 f"({res.samples_recv / SR:.1f}s)")
    lines.append(f"  窗口数 / 失败   = {len(res.wins)} / {res.failures}")
    floors = [w.floor for w in res.wins if w.floor is not None]
    if floors:
        first_cal = next((w.start_ms for w in res.wins if w.calibrated), None)
        lines.append(f"  floor_dbfs      = {min(floors):.1f} ~ {max(floors):.1f}"
                     f"（首次 calibrated 在 {first_cal} ms）")
    good = [w for w in res.wins if w.snr_db is not None]
    if not good:
        lines.append("  snr_db 全部为 None —— 该版本感知只给 noise.*，"
                     "SNR 未产出（改动一的 snr 覆盖无从谈起）")
    if good:
        d = [w.snr_db - w.truth_snr for w in good]
        lats = [w.latency_ms for w in good]
        lines.append(f"  snr_db          = {min(w.snr_db for w in good):.1f}"
                     f" ~ {max(w.snr_db for w in good):.1f} dB"
                     f"（中位 {statistics.median(w.snr_db for w in good):.1f}）")
        lines.append(f"  真值 SNR        = {good[0].truth_snr:.1f} dB")
        lines.append(f"  snr - 真值      = 中位 {statistics.median(d):+.1f} dB")
        lines.append(f"  查询延迟        = 中位 {statistics.median(lats):.0f} ms"
                     f" 最大 {max(lats):.0f} ms")
        med = statistics.median(d)
        if med < 8:
            lines.append("    [结论] 感知算在**原始近端**上 —— 改动一有质变")
        elif med > 15:
            lines.append("    [结论] 明显高于真值 ⇒ 疑似算在 SE/AEC 之后 —— "
                         "改动一只上 shadow")
        else:
            lines.append("    [结论] 介于两者之间，需结合真实录音再判")
    burst_in = [w for w in res.wins
                if w.burst and w.burst.get("detected")]
    if burst_in:
        lines.append(f"  burst 检出窗口  = {len(burst_in)}，类型="
                     f"{sorted({str(w.burst.get('type')) for w in burst_in})}")
    else:
        lines.append("  burst 检出窗口  = 0（若插入了敲击声，说明检不出或阈值高）")
    if res.errors:
        lines.append(f"  错误: {res.errors[:5]}")
    lines.append("=" * 70)
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="AEC 感知（enable_perception）探针")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--burst-at", type=float, default=3.0,
                   help="在该秒数插入 5 个冲击脉冲（0 = 不插）")
    p.add_argument("--pattern", default="vad", choices=["vad", "talk"],
                   help="vad=2s 静音/2s 说话交替（噪声底标定需要静音段）；"
                        "talk=连续说话")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    burst = args.burst_at if args.burst_at > 0 else None
    try:
        res = asyncio.run(run_probe(args.url, args.seconds, burst,
                                    args.verbose, args.pattern))
    except Exception as exc:  # noqa: BLE001
        print(f"[FATAL] {type(exc).__name__}: {exc}")
        raise SystemExit(1)
    print(summarize(res))


if __name__ == "__main__":
    main()
