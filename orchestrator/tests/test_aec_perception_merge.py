#!/usr/bin/env python3
"""AEC 感知合并（``run_aec_perception`` / ``_push_asr_state_if_changed``）。

锁住四件事：

1. **只覆盖 ``snr_db`` 和 ``noise.burst``** —— ``floor_dbfs`` / ``overlap``
   等 ASR 独有字段原样保留；
2. **静音窗剔除只作用于 snr**：近端能量低于「噪底 + 6dB」的窗口不采纳
   snr（否则正常说话会被 IC 判「没听清」），但 burst 照常采纳（突发噪声
   典型就发生在静音里）；
3. ``shadow`` 只打日志、不改快照；``off`` 完全不查；
4. 查询失败/游标卡住时**回退 ASR 的值**，且游标不会永久卡在同一窗口。

    python -m orchestrator.tests.test_aec_perception_merge
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from orchestrator.clock import SR  # noqa: E402
from orchestrator.session import OrchestratorSession  # noqa: E402

_failures: list = []


def check(cond: bool, msg: str) -> None:
    print(f"  [{'OK' if cond else 'FAIL'}] {msg}")
    if not cond:
        _failures.append(msg)


class FakeAec:
    """最小 AEC 客户端：只实现感知查询用到的那几项。"""

    def __init__(self) -> None:
        self.samples_sent = 0
        self.perception_enabled = True
        self.closed = False
        self.queries: list = []
        self.responses: list = []

    @property
    def sent_ms(self) -> int:
        return int(self.samples_sent * 1000 // SR)

    async def query_perception(self, a: int, b: int, timeout: float = 1.0):
        self.queries.append((a, b))
        if self.responses:
            return self.responses.pop(0)
        return {"snr_db": None,
                "noise": {"burst": {"detected": False}}}

    def feed(self, seconds: float) -> None:
        self.samples_sent += int(seconds * SR)


class FakeState:
    def __init__(self, sess) -> None:
        self.sess = sess

    def to_dict(self) -> dict:
        return dict(self.sess.asr_state)


class FakeAsr:
    def __init__(self, sess) -> None:
        self.state = FakeState(sess)


def make_session(mode: str):
    sess = OrchestratorSession("perctest", {"aec_perception": mode,
                                            "omni_vision": False})
    sess.asr_state = {
        "user_speaking_confidence": "HIGH",
        "barge_in_confidence": "LOW",
        "transcript": "把温度调到二十六度",
        "asr_confidence": "HIGH",
        "turn_complete_confidence": "MEDIUM",
        # —— ASR（降噪后）的感知值：改动前的来源
        "language": "zh",
        "language_prob": 0.99,
        "snr_db": 31.5,
        "noise": {"floor_dbfs": -46.0,
                  "burst": {"detected": False, "prob": 0.0}},
        "overlap": {"detected": False, "prob": 0.1},
    }
    sess.asr = FakeAsr(sess)
    sess.aec = FakeAec()
    return sess


def loud_block() -> np.ndarray:
    """0.2 幅度（≈ -14dBFS）：明显高于噪底。"""
    return np.full((1, 1600), 0.2, dtype=np.float32)


def quiet_block() -> np.ndarray:
    """0.0005 幅度（≈ -66dBFS）：静音。"""
    return np.full((1, 1600), 0.0005, dtype=np.float32)


def last_state(sess) -> dict:
    """取最近一次投给下游的 AsrStateUpdate。"""
    st = None
    while not sess._down_q.empty():
        ev = sess._down_q.get_nowait()
        if getattr(ev, "kind", "") == "asr.state":
            st = ev.state
    return st or {}


def feed_blocks(sess, n: int, block) -> None:
    """模拟 ``on_audio``：先记电平，再推进 AEC 送样轴。"""
    for _ in range(n):
        sess._perc_note_mic(block)
        sess.aec.feed(0.1)


async def case_apply_override() -> None:
    print("\n[1] apply：覆盖 snr/burst，保留 ASR 独有字段")
    sess = make_session("apply")
    # 先有 0.4s 静音把噪底压低，再 0.8s 语音（待查窗口全在语音里）
    feed_blocks(sess, 4, quiet_block())
    feed_blocks(sess, 8, loud_block())
    sess._perc_cursor_ms = 400          # 窗口 [400,700) 全是语音
    sess.aec.responses = [
        {"snr_db": 12.0, "noise": {"floor_dbfs": -20.0,
                                   "burst": {"detected": True,
                                             "prob": 1.0, "type": "pop"}}},
    ]
    await sess._perc_step()
    sess._push_asr_state_if_changed()
    st = last_state(sess)
    check(st.get("snr_db") == 12.0,
          f"snr_db 被覆盖为 AEC 的值（实际 {st.get('snr_db')}）")
    nz = st.get("noise") or {}
    burst = nz.get("burst") or {}
    check(burst.get("detected") is True and burst.get("type") == "pop",
          f"noise.burst 被覆盖（实际 {burst}）")
    check(nz.get("floor_dbfs") == -46.0,
          f"floor_dbfs 保留 ASR 的值（实际 {nz.get('floor_dbfs')}）")
    check((st.get("overlap") or {}).get("prob") == 0.1,
          "overlap 保留 ASR 的值")
    check(st.get("language") == "zh", "语种保留 ASR 的值")


async def case_silence_gate() -> None:
    print("\n[2] 静音窗：snr 不采纳，burst 照常采纳")
    sess = make_session("apply")
    # 3 块语音 → 10 块静音（噪底快降到静音电平），再查全静音窗
    feed_blocks(sess, 3, loud_block())
    feed_blocks(sess, 10, quiet_block())
    # 直接查一个**全静音**的窗口 [600, 900)
    sess._perc_cursor_ms = 600
    sess.aec.responses = [
        {"snr_db": 2.0, "noise": {"burst": {"detected": True,
                                            "prob": 0.9, "type": "pop"}}},
    ]
    await sess._perc_step()
    sess._push_asr_state_if_changed()
    st = last_state(sess)
    check(st.get("snr_db") == 31.5,
          f"静音窗的 snr 不覆盖 ASR（实际 {st.get('snr_db')}）")
    burst = (st.get("noise") or {}).get("burst") or {}
    check(burst.get("detected") is True,
          "静音窗的 burst 仍然采纳（突发噪声就在静音里）")


async def case_shadow() -> None:
    print("\n[3] shadow：查得到但不改快照")
    sess = make_session("shadow")
    feed_blocks(sess, 8, loud_block())
    sess.aec.responses = [{"snr_db": 12.0,
                           "noise": {"burst": {"detected": True,
                                               "type": "pop"}}}]
    await sess._perc_step()
    sess._push_asr_state_if_changed()
    st = last_state(sess)
    check(st.get("snr_db") == 31.5,
          f"shadow 不覆盖 snr（实际 {st.get('snr_db')}）")
    burst = (st.get("noise") or {}).get("burst") or {}
    check(burst.get("detected") is False, "shadow 不覆盖 burst")
    check(sess._perc_done == 1, "shadow 仍然真的查了一次")


async def case_off() -> None:
    print("\n[4] off：不开感知、不起任务")
    sess = make_session("off")
    await sess.run_aec_perception()
    check(sess.aec.queries == [], "off 模式一次都没查")
    check(sess._perc_values() is None, "_perc_values 返回 None")


async def case_failure_fallback() -> None:
    print("\n[5] 查询失败：回退 ASR 的值 + 游标不永久卡住")
    sess = make_session("apply")
    feed_blocks(sess, 8, loud_block())
    sess.aec.responses = [None, None]
    await sess._perc_step()
    check(sess._perc_cursor_ms == 0, "失败时游标不推进")
    sess._push_asr_state_if_changed()
    st = last_state(sess)
    check(st.get("snr_db") == 31.5, "没有可用窗口 → 保留 ASR 的值")
    # 模拟长时间失败：卡住超过 5s 后跳窗
    sess._perc_stuck_since -= 6.0
    await sess._perc_step()
    check(sess._perc_cursor_ms == 300,
          f"卡住 5s 后跳过该窗（实际 {sess._perc_cursor_ms}）")


async def case_burst_hold() -> None:
    print("\n[6] burst 保持 2.5s 后回落")
    sess = make_session("apply")
    # 先铺 0.8s 语音（噪底留在语音电平，窗口能过门）
    feed_blocks(sess, 8, loud_block())
    sess.aec.responses = [
        {"snr_db": 12.0, "noise": {"burst": {"detected": True, "type": "pop"}}},
    ]
    await sess._perc_step()
    check(sess._perc_values()["burst"] is True, "刚检到 → True")
    # 之后 3.6s 都是「无突发」的新窗口（每轮铺 300ms 才能查一窗）
    for _ in range(12):
        feed_blocks(sess, 3, loud_block())
        await sess._perc_step()
    vals = sess._perc_values()
    check(vals is not None and vals["burst"] is False,
          f"2.5s 无新突发 → 回落 False（实际 {vals and vals['burst']}）")


def main() -> None:
    asyncio.run(case_apply_override())
    asyncio.run(case_silence_gate())
    asyncio.run(case_shadow())
    asyncio.run(case_off())
    asyncio.run(case_failure_fallback())
    asyncio.run(case_burst_hold())
    print()
    if _failures:
        print(f"FAILED: {len(_failures)} 项")
        for m in _failures:
            print(f"  - {m}")
        raise SystemExit(1)
    print("ALL OK")


if __name__ == "__main__":
    main()
