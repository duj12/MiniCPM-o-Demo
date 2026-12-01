#!/usr/bin/env python3
"""视频帧时刻的宽松映射回归（离线，不连服务）。

AGV 现场（106:8103）的症状：客户端明明按 25fps 送帧（实测 24 帧/秒），
但录制里每 2~4 帧是同一张图、看起来只有 ~10fps；8773 人脸只收到 ~10Hz。

根因链：
  1. AlsaServer 音频路径的 ``ctx_time`` 是「设备时间戳 + 到达墙钟」反推的
     （页面 ``alsaCtxTimeOf``），网络到达抖动几十 ms 直接进锚点；
  2. ``SampleClock._ensure_fit`` 的残差门是 20ms（AEC 要 ±5ms，门必须严），
     于是拟合**永远不成形**（日志里 ``残差=-1.0ms``）；
  3. ``Session._frame_time_ms`` 退回 ``clock.now()`` —— 它只由 100ms 的
     音频块推进 ⇒ 每 2~4 帧拿到同一个时刻。

这里断言：同样一份**带 ±50ms 抖动**的锚点，
  · 严格拟合确实被拒（否则本用例测不到问题）
  · 宽松映射（标称斜率 + 偏移中位数）给出采样级且单调的时间戳
  · 25fps 的帧在 1s 内有 ~25 个不同的毫秒值（不是 10 个）

    python -m orchestrator.tests.test_frame_time_loose
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from orchestrator.clock import SR, SampleClock  # noqa: E402

_failures: list = []


def check(cond: bool, msg: str) -> None:
    print(f"  [{'OK' if cond else 'FAIL'}] {msg}")
    if not cond:
        _failures.append(msg)


def drive(noise_ms: float, dur_ms: int = 5_000):
    """按真实节奏喂锚点与帧，返回 (clock, [(t_ms, 帧时刻或 None)])。"""
    rng = random.Random(7)
    clk = SampleClock()
    base_ctx = 10.0          # 浏览器 ctx 的任意起点
    base_sample = 8_000      # 会话采样轴上的任意起点
    clk.advance(base_sample)

    frames: list = []
    next_anchor = 0
    for t in range(0, dur_ms + 1, 20):      # 20ms 一拍：锚点 100ms，帧 40ms
        if t >= next_anchor:
            jitter = (rng.random() * 2 - 1) * noise_ms / 1000.0
            clk.advance(1600)               # 每 100ms 一块
            clk.record_anchor(base_ctx + t / 1000.0 + jitter,
                              base_sample + t * SR // 1000)
            next_anchor += 100
        if t % 40 == 0:
            s = clk.ctx_to_sample_loose(base_ctx + t / 1000.0)
            frames.append((t, None if s is None else s * 1000 // SR))
    return clk, frames


def main() -> None:
    print("① 干净锚点：严格拟合仍可用（没被改坏）")
    clk = SampleClock()
    clk.advance(8000)
    for i in range(5):
        clk.record_anchor(10.0 + i * 0.1, 8000 + i * 1600)
    s_strict = clk.ctx_to_sample(10.45)
    check(s_strict is not None,
          f"严格拟合可用（10.45s → {s_strict} 采样）")
    check(abs((s_strict or 0) - 8000 - 0.45 * SR) <= 2,
          "严格拟合约等于真值（±2 采样）")

    print("② 带 ±50ms 网络抖动的锚点：严格拟合被拒、宽松映射补上")
    clk, frames = drive(noise_ms=50.0)
    check(clk.ctx_to_sample(13.0) is None,
          "严格拟合被残差门拒绝（这正是 AGV 的情况）")
    # 前 3 个锚点之前（<300ms）本来就该返回 None，从 300ms 起逐帧有值
    settled = [(t, ms) for t, ms in frames if t >= 300]
    check(all(ms is not None for _, ms in settled),
          f"300ms 之后每帧都有时刻（{len(settled)} 帧）")

    print("③ 25fps 的帧不能塌成 100ms 粒度")
    win = [ms for t, ms in settled if 1000 <= t < 2000]
    uniq = len(set(win))
    check(uniq >= 24, f"t∈[1,2)s 内有 {uniq} 个不同毫秒值（≥24；退化时是 10）")

    print("④ 时间轴单调不倒退（人脸 provider 的单调保护不会误丢帧）")
    vals = [ms for _, ms in settled]
    back = sum(1 for a, b in zip(vals, vals[1:]) if b < a)
    check(back == 0, f"倒退了 {back} 处")

    print("⑤ 锚点断流超过 TTL 后不再外推")
    import time as _t
    clk2 = SampleClock()
    clk2.advance(8000)
    for i in range(4):
        clk2.record_anchor(10.0 + i * 0.1, 8000 + i * 1600)
    real_monotonic = _t.monotonic()
    # 把锚点墙钟整体推回 5s 前 —— 模拟音频已经断流
    clk2._anchors = type(clk2._anchors)(
        (a._replace(wall=a.wall - 5.0) for a in clk2._anchors),
        maxlen=32)
    check(clk2.ctx_to_sample_loose(10.5) is None,
          "过旧锚点返回 None（调用方退回 clock.now）")
    check(_t.monotonic() - real_monotonic < 1.0, "（用例本身没卡住）")

    print()
    if _failures:
        print(f"[FAIL] {len(_failures)} 项未通过")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("[OK] 全部通过")


if __name__ == "__main__":
    main()
