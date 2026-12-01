#!/usr/bin/env python3
"""唇动切分回归（离线，不连服务）。

三块断言：

  ① ``LipCutGate`` 状态机 —— 武装 / 静音触发 / invalid 不算沉默 / 冷却；
  ② ``AsrClient.recv_loop`` —— 中途切分产生的 ``is_final`` **不能**退出
     接收循环（早先无条件 return，切一次 ASR 就永久冻结）；
  ③ ``AsrClient.ms_to_sample`` —— 切分后服务端把时间轴归零，毫秒值要加回
     切点偏移（实测：切在 11.5s，下一段 ``start_time`` 是 30ms）。

    python -m orchestrator.tests.test_lip_cut
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from orchestrator.asr.client import AsrClient  # noqa: E402
from orchestrator.asr.lip_cut import SR, LipCutGate  # noqa: E402

_failures: list = []


def check(cond: bool, msg: str) -> None:
    print(f"  [{'OK' if cond else 'FAIL'}] {msg}")
    if not cond:
        _failures.append(msg)


# ---------------------------------------------------------------------- #
#  ① 状态机
# ---------------------------------------------------------------------- #

def test_gate() -> None:
    print("① LipCutGate 状态机")

    g = LipCutGate(arm_ms=240, silence_ms=40, cooldown_s=0.8)
    ms = SR // 1000

    # 段不活跃：说什么都没用
    check(not g.step(0, True, True), "段未活跃时永不触发")
    g.segment_started()

    # 武装前闭嘴：不触发（背景人声/路人场景）
    check(not g.step(0, True, False), "未武装时闭嘴不触发")
    check(not g.armed, "闭嘴不会武装")

    # 说话 200ms：还不够
    check(not g.step(0, True, True), "说话第一帧不触发")
    check(not g.step(200 * ms, True, True), "说话 200ms 仍不触发")
    check(not g.armed, "说话 200ms 尚未武装（阈值 240ms）")
    # 到 240ms：武装
    g.step(240 * ms, True, True)
    check(g.armed, "持续说话 240ms 后武装")

    # invalid 帧不算沉默
    check(not g.step(300 * ms, False, False), "invalid 帧不触发")
    check(not g.step(340 * ms, False, False), "连续 invalid 也不触发")
    check(g.armed, "invalid 帧不会解除武装")

    # 第一帧静音：只记起点；第二帧（+40ms）触发
    check(not g.step(400 * ms, True, False), "静音第一帧不触发")
    check(g.step(440 * ms, True, False), "静音满 40ms 触发")

    # 冷却：立刻再触发会被压住
    g.fired(now=1.0)
    g.step(500 * ms, True, True)
    g.step(800 * ms, True, True)
    check(g.armed, "冷却期内仍可武装")
    check(not g.step(900 * ms, True, False, now=1.1), "冷却期内不触发")
    check(not g.step(960 * ms, True, False, now=2.0), "冷却后静音第一帧只记起点")
    check(g.step(1000 * ms, True, False, now=2.0), "冷却结束后静音满 40ms 可再触发")

    # 段关闭后重新开始：要重新武装
    g.segment_closed()
    check(not g.step(1000 * ms, True, True, now=3.0), "段关闭后不触发")
    g.segment_started()
    check(not g.armed, "新段需要重新武装")
    check(g.step(1000 * ms, True, False, now=3.0) is False,
          "新段闭嘴不触发（未武装）")

    # 短促一瞥（0.2s）不够武装 —— f712 的笑声毛刺就是这种
    g2 = LipCutGate(arm_ms=240, silence_ms=40, cooldown_s=0.8)
    g2.segment_started()
    g2.step(0, True, True)
    g2.step(120 * ms, True, True)
    g2.step(160 * ms, True, False)
    check(not g2.armed, "0.16s 的说话毛刺不会武装")


# ---------------------------------------------------------------------- #
#  ② 接收循环：中途切分的 is_final 不能退出
# ---------------------------------------------------------------------- #

class _FakeWS:
    def __init__(self) -> None:
        self.q: asyncio.Queue = asyncio.Queue()
        self.sent: list = []

    async def recv(self):
        item = await self.q.get()
        if item is None:
            raise RuntimeError("closed")
        return item

    async def send(self, data) -> None:
        self.sent.append(data)


def _msg(text: str, final: bool, mode: str = "2pass-offline") -> str:
    return json.dumps({"mode": mode, "text": text, "is_final": final,
                       "state": {"turn_complete_confidence": "HIGH",
                                 "transcript": text}})


async def _recv_scenario() -> None:
    c = AsrClient("ws://fake")
    c.ws = _FakeWS()
    seen: list = []
    task = asyncio.create_task(c.recv_loop(lambda m: seen.append(m)))

    await c.ws.q.put(json.dumps({"mode": "2pass-online", "text": "你",
                                 "state": {"user_speaking_confidence": "HIGH"}}))
    # 中途切分产生的 final（模拟 cut_segment 之后服务端的收尾帧）
    await c.ws.q.put(_msg("你好。", True))
    await asyncio.sleep(0.05)
    check(not task.done(), "中途切分的 is_final 不会退出接收循环")
    check(len(seen) == 2, f"两条消息都回调了（实际 {len(seen)}）")

    # 空的中途收尾帧：直接跳过（不能喂 tracker，否则会把状态清零）
    await c.ws.q.put(_msg("", True))
    await asyncio.sleep(0.05)
    check(len(seen) == 2, "空的中途收尾帧被跳过，不进下游")

    # 真正的流结束：finish() 之后才允许退出
    c._ending = True
    await c.ws.q.put(_msg("再见。", True))
    await asyncio.wait_for(task, 2.0)
    check(c._end_seen, "流结束时 _end_seen 置位（drain 靠它）")

    # finish() 必须设置 _ending
    c2 = AsrClient("ws://fake")
    c2.ws = _FakeWS()
    await c2.finish()
    check(c2._ending and c2.ws.sent, "finish() 设置 _ending 并发结束消息")


# ---------------------------------------------------------------------- #
#  ③ 时间轴重基准
# ---------------------------------------------------------------------- #

async def _rebase_scenario() -> None:
    c = AsrClient("ws://fake")
    c.ws = _FakeWS()
    c.stream_t0 = 1000                 # 流起点在会话轴上的采样位置
    c.samples_sent = 11 * SR + 8000    # 切点时已送 11.5s
    ok = await c.cut_segment()
    check(ok, "cut_segment 成功")
    sent = json.loads(c.ws.sent[-1])
    check(sent == {"is_speaking": False}, "切分发的是 is_speaking=false")
    check(c.cuts == 1, "cuts 计数 +1")
    # 切点之后服务端时间轴归零：30ms 应换算成 11.5s + 30ms
    want = 1000 + int(round((11500 + 30) * SR / 1000.0))
    check(c.ms_to_sample(30) == want,
          f"切分后毫秒值加回切点偏移（{c.ms_to_sample(30)} == {want}）")
    # 没有切分时行为不变
    c2 = AsrClient("ws://fake")
    c2.stream_t0 = 0
    check(c2.ms_to_sample(1000) == SR, "未切分时 ms_to_sample 与原行为一致")


def main() -> None:
    asyncio.run(_scenario_runner())
    test_gate()
    print()
    if _failures:
        print(f"[FAIL] {len(_failures)} 项未通过")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("[OK] 全部通过")


async def _scenario_runner() -> None:
    print("② 接收循环（中途切分）")
    await _recv_scenario()
    print("③ 时间轴重基准")
    await _rebase_scenario()


if __name__ == "__main__":
    main()
