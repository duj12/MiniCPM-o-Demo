#!/usr/bin/env python3
"""Orchestrator 入口 —— 浏览器 WS 服务。

一条浏览器连接 = 一个 ``OrchestratorSession``，它把音视频输入扇出给
AEC/ASR/OmniLLM/人脸，并把下游决策变成 TTS 播报。

    python -m orchestrator.main --port 8100

环境变量见 ``orchestrator/config.py``。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import ssl
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import Request, WebSocket  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from orchestrator.downstream.interface import Cancel  # noqa: E402
# ⚠️ 必须模块级导入：本文件有 ``from __future__ import annotations``，
# 所有注解都延迟成字符串，FastAPI 在**模块全局命名空间**里解析它们。
# 放在函数内 import 会导致 ``NameError: name 'WebSocket' is not defined``。

from orchestrator.config import Settings, resolve_perception_mode  # noqa: E402
from orchestrator.protocol import (  # noqa: E402
    AudioChunk,
    ErrorMsg,
    PlaybackReceiptMsg,
    SessionReady,
    decode_audio_b64,
    decode_pcm8_b64,
    to_json,
)
from orchestrator.session import OrchestratorSession  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("orchestrator")


class SessionRegistry:
    """活跃会话登记（阶段 6 的观测/回收基础）。"""

    def __init__(self) -> None:
        self.sessions: dict = {}

    def add(self, sid: str, s: OrchestratorSession) -> None:
        self.sessions[sid] = s

    def remove(self, sid: str, sess=None) -> None:
        """摘掉登记。

        ⚠️ 给了 `sess` 就**只在该 sid 还是它**时才摘。摘除现在发生在收尾
        **跑完之后**（见 `_shutdown_session`），而收尾要几秒；这几秒里
        同一个 sid 理论上可能已被新连接顶掉，不校验就会把新会话误摘。
        """
        if sess is not None and self.sessions.get(sid) is not sess:
            return
        self.sessions.pop(sid, None)

    def stats(self) -> dict:
        return {
            "active_sessions": len(self.sessions),
            "sessions": {
                sid: dict(s.stats) for sid, s in self.sessions.items()
            },
        }


REGISTRY = SessionRegistry()

# 收尾任务集合：会话清理需要几秒（等 ASR 最终结果），而客户端断开时
# 处理协程已被取消 —— 清理必须放在独立任务里跑完，否则尾部数据丢失，
# 且 CancelledError 会逃逸成 uvicorn 的 ASGI 异常。
# 持有引用防止被 GC，done 回调里移除。
SHUTDOWN_TASKS: set = set()

# 声学延迟的持久化记录（按设备分组，跨会话复用）
from orchestrator.delay_store import DelayStore  # noqa: E402
DELAY_STORE = DelayStore()

#: 后台任务取消后最多等多久才放弃（见 `_shutdown_session`）。
_TASK_CANCEL_TIMEOUT_S = 5.0


def _describe_task(t: "asyncio.Task") -> str:
    """给后台任务一个**看得懂**的名字 —— 卡住时用来指认是谁。

    建任务时没起名（`create_task` 不命名就只有 "Task-37" 这种），真正的
    信息在协程上：`run_tick` / `run_asr_recv` / `OmniClient.recv_loop` …
    """
    try:
        coro = t.get_coro()
    except Exception:  # noqa: BLE001
        return repr(t)
    name = (getattr(coro, "__qualname__", None)
            or getattr(coro, "__name__", None)
            or type(coro).__name__)
    return f"{name}({t.get_name()})"


def _retrieve_quietly(fut: "asyncio.Future") -> None:
    """取走异常，免得解释器打 "Task exception was never retrieved" 噪声。

    给放弃等待的任务挂 done 回调用：它们退出时已经没人 await 了。
    """
    if not fut.cancelled():
        fut.exception()


async def _shutdown_session(sess: OrchestratorSession, sid: str,
                            cfg: Settings, tasks: list) -> None:
    """优雅收尾 + 关闭。在独立任务里跑，不受客户端取消影响。

    ⚠️ 后台任务（AEC/ASR 接收循环）**必须活到 drain 结束** —— drain 正是
    靠它们在收尾部的输出。所以取消放在最后，而不是在 handle_client 的
    finally 里。
    """
    try:
        await asyncio.wait_for(sess.drain("client_disconnect"),
                               timeout=cfg.drain_timeout_s)
    except asyncio.TimeoutError:
        logger.warning("[%s] 收尾超时（%.0fs），强制关闭", sid, cfg.drain_timeout_s)
    except asyncio.CancelledError:
        logger.info("[%s] 收尾被取消", sid)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[%s] 收尾异常: %s", sid, exc)

    # drain 完成后才停后台任务
    for t in tasks:
        t.cancel()
    if tasks:
        # ⚠️⚠️ **不能裸 `await gather`**。
        #
        # `Task.cancel()` 只是**请求**取消。只要有一个后台任务赖着不退
        # （阻塞在同步 I/O、吞掉 CancelledError、卡在 finally 的 await 上），
        # 裸 gather 就**永远等下去** —— 而 `sess.close()` 在它后面，于是整条
        # 收尾链断在这里，而且**一行日志都不会有**（`close()` 的第一句才是
        # 第一条日志）。后果：
        #   · 远端人脸会话不释放 ⇒ 占着 `G1_FACE_MAX_SESSIONS` 槽位挂到
        #     300s TTL（105 上泄漏满 4 个，之后每路吃 503、整场没有人脸）
        #   · 进程内 IC Engine 不关闭，`[sid] 会话结束` 永不打印
        #   · `SHUTDOWN_TASKS` 永久持有这个卡住的任务
        #
        # 实测（2026-10-08）：105 上 10 个走到「强制关闭」的会话里卡死 2 个；
        # 106 旧 grpc 版也卡过 1 个，**且那两次收尾并没有重叠** —— 所以这
        # 与 IC 模式、与是否并发都无关。判据：日志里只有
        # 「收尾超时（20s），强制关闭」，没有「会话 <sid> 关闭（client_disconnect）」。
        #
        # 这里给它一个**上限**：超时就带着没退出的任务继续往下走。它们仍在
        # 泄漏，但收尾能走完 —— 宁可少收一个后台任务，也不能不解人脸会话。
        _done, pending = await asyncio.wait(
            tasks, timeout=_TASK_CANCEL_TIMEOUT_S)
        if pending:
            for t in pending:
                t.add_done_callback(_retrieve_quietly)
            logger.warning(
                "[%s] %d/%d 个后台任务取消后未退出（>%gs），"
                "带着它们继续收尾 —— 未退出: %s",
                sid, len(pending), len(tasks), _TASK_CANCEL_TIMEOUT_S,
                ", ".join(sorted(_describe_task(t) for t in pending)))

    try:
        await sess.close("client_disconnect")
    except Exception as exc:  # noqa: BLE001
        logger.warning("[%s] 关闭异常: %s", sid, exc)
    # 汇总到全局指标
    try:
        from orchestrator.metrics import GLOBAL
        GLOBAL.on_end(sess.metrics, failed=bool(sess.error))
    except Exception:  # noqa: BLE001
        pass
    logger.info("[%s] 会话结束\n%s", sid, sess.summary())
    # ⚠️⚠️ **摘会话必须在这里，不能早**。
    #
    # `sess.close()` 里的 `on_session_end` → `IC.end_session()` →
    # `ExpressionSink.stop()` 要 `POST /v1/stop`，而那个端点靠
    # `_find_session` 查 `REGISTRY`。早先摘在 `handle_client` 的 finally
    # 里（socket 一断就摘），于是收尾还在后台跑、会话已经查不到 ——
    # 实测 2026-10-13（106）：**55 次 `/v1/stop` 全部 404**，
    # `外部请求停止播报` 成功 0 次。
    #
    # 晚摘这几秒不影响「唯一活跃会话兜底」：Agent 回调带 `X-Session-Id`，
    # 走的是精确匹配那条路（`_find_session` 只在**没带** sid 时才用兜底）。
    #
    # 传 `sess` 是防「收尾期间同 sid 被新连接顶掉」—— 见 `remove`。
    REGISTRY.remove(sid, sess)


# ====================================================================== #
#  组件装配
# ====================================================================== #

async def build_session(sid: str, cfg: Settings, send_to_client,
                        hello: Optional[dict] = None) -> OrchestratorSession:
    """为一个浏览器连接装配所有组件。

    ``hello`` 是客户端首条 ``session.start`` 消息 —— **必须在装配前传入**，
    因为 AEC 模式要据此决定是否连云端（早先在装配后才读，导致用户选的
    "算法服务"被 config 默认的 "browser" 覆盖，云端 AEC 根本没连上）。
    """
    sess = OrchestratorSession(sid, config=vars(cfg))
    sess.send_to_client = send_to_client
    # 感知模式：终端在 session.start 里声明，环境变量优先。
    sess.perception_mode, _perception_source = resolve_perception_mode(
        cfg.perception_mode, hello)
    if _perception_source == "env-overrides-caps":
        logger.warning("[%s] 感知模式以环境变量为准: %s（客户端声明被覆盖）",
                       sid, sess.perception_mode)
    elif _perception_source != "default":
        logger.info("[%s] 感知模式: %s（来源 %s）",
                    sid, sess.perception_mode, _perception_source)
    # 采集端以模式为唯一依据：环境变量要开、模式里没有的，一律不装并告警。
    from orchestrator.perception import (
        describe_enabled,
        producer_conflicts,
        uses_vision,
    )
    for conflict in producer_conflicts(
        sess.perception_mode,
        enable_face=bool(cfg.enable_face),
        omni_vision=bool(cfg.omni_vision),
        omni_describe=bool(cfg.omni_describe),
    ):
        logger.warning("[%s] %s", sid, conflict)
    # 只有完整版才有视觉：别的模式不跑 Omni 视觉/描述（帧也不喂）。
    sess._omni_vision = bool(cfg.omni_vision) and uses_vision(sess.perception_mode)
    # 描述同样要按模式收口：只挡下游的 Describe 不够 —— session 自己的
    # 滚动循环 / 断句触发也会跑，face_voice 下它们只会空转并刷告警。
    describe_on = describe_enabled(sess.perception_mode, cfg.omni_describe)
    sess._desc_enabled = describe_on
    # 用户选择的 AEC 模式优先于 config 默认值
    if hello and hello.get("aec_mode"):
        sess.aec_mode = str(hello["aec_mode"])
    # 原始视频录制：**只认前端显式请求**。不能默认开 —— replay 工具也会
    # 连进来发 video_face，默认开就会在复现时又写一份原始转储，越滚越多。
    sess.enable_raw_record(bool(hello and hello.get("record_raw")))

    # ---- AEC ----
    # 只有「算法服务 AEC」模式才连云端；「浏览器原生 AEC」在前端做，
    # 连过去只是白跑一次云往返（实测该服务在此延迟下还相当于直通）。
    mode = getattr(sess, "aec_mode", cfg.aec_mode)
    sess.aec_mode = mode
    if cfg.enable_aec and mode == "service":
        from orchestrator.aec.client import AecClient
        # 感知（snr_db / noise.burst）在**原始近端**上算 —— 见 config.aec_perception。
        # 老版服务不认这个 option，AecClient.connect() 会自动降级重连。
        sess.aec = AecClient(
            cfg.aec_url, connection_id=sid,
            enable_perception=(sess.aec_perception_mode != "off"))
    elif mode == "browser":
        logger.info("[%s] AEC 模式=browser —— 不连云端 AEC（前端原生处理）", sid)

    # ---- ASR ----
    if cfg.enable_asr:
        from orchestrator.asr.client import AsrClient, AsrConfig
        # 客户端可在 session.start 里覆盖几个**调参性质**的字段
        # （vad_tail_sil / turnsense_incomplete_wait_ms / 两个置信度阈值），
        # 便于在页面上直接试不同切句敏感度，不用改代码重启。
        # 白名单见 AsrConfig.CLIENT_OVERRIDABLE —— 像 mode / chunk_size
        # 这种改了会让识别跑不起来的字段不开放。
        asr_cfg = AsrConfig()
        # 感知总开关由部署侧定（ORCH_ASR_PERCEPTION），**不让前端单会话改**：
        # 服务端模型是全局加载的，逐会话开关只会让排查时更难说清"到底开没开"。
        asr_cfg.enable_perception = bool(cfg.asr_perception)
        if hello:
            applied = asr_cfg.apply_overrides(hello.get("asr"))
            if applied:
                logger.info("[%s] ASR 参数被客户端覆盖: %s", sid, applied)
        sess.asr = AsrClient(cfg.asr_url, config=asr_cfg, wav_name=sid)

    # ---- OmniLLM ----
    if cfg.enable_omni:
        from orchestrator.omni.client import OmniClient
        from orchestrator.downstream.interface import (
            OmniDelta, OmniDescription, OmniResponseDone, OmniTurnSense,
        )

        def on_omni_event(ev: dict) -> None:
            t = ev.get("type")
            now = sess.clock.now()
            if t == "turn.turnsense":
                sess.post_downstream(OmniTurnSense(
                    t=now, label=str(ev.get("label") or "")))
            elif t == "response.output.delta":
                # ---- 后端度量（计划 §4.2D 的埋点）----
                # `listen` 回执带着 `metrics`：`kv_cache_length` 是**持续推帧**
                # 的直接成本证据（帧到达即 prefill 进 KV），`vision_tokens`
                # 是每次看图的实际 token 数。早先这里整块丢弃 ⇒ 只能靠体感
                # 判断"少描述有没有抑制 KV 增长"。**只记数，不改任何行为。**
                met = ev.get("metrics")
                if isinstance(met, dict):
                    for key in ("kv_cache_length", "vision_tokens", "vision_slices"):
                        val = met.get(key)
                        if isinstance(val, (int, float)):
                            sess.stats[f"omni_{key}"] = val
                    kv = met.get("kv_cache_length")
                    if isinstance(kv, (int, float)):
                        sess.stats["omni_kv_max"] = max(
                            sess.stats.get("omni_kv_max", 0), int(kv))
                sess.post_downstream(OmniDelta(
                    t=now,
                    delta_kind=ev.get("kind", "text"),
                    text=ev.get("text"),
                ))
            elif t == "response.done":
                # 计数器供 drain 观察「本轮是否已结束」——不去窥探事件队列
                # （run_downstream 是同一队列的消费者，会互抢）
                sess.stats["omni_done"] = sess.stats.get("omni_done", 0) + 1
                text = ev.get("text", "") or ""
                response_id = str(ev.get("response_id") or "")
                # ⚠️ **分流**：这一轮是我们主动请求的"描述"还是"对话回复"？
                #    服务端不区分（同一条连接、同一个 API），只有我们知道自己
                #    发过 `Describe` ⇒ 由 `take_omni_stage()` 回答（**读走即清**，
                #    两条路互斥）。
                #
                #    getattr 兜底：老版本 session 没有这个方法（两个文件不同步
                #    时不该让整个 omni 回调炸掉 —— 那会让**所有** omni 事件
                #    都断掉）。
                take = getattr(sess, "take_omni_stage", None)
                try:
                    # 传 text：session 用它算**这一轮描述的成本**（耗时/字数）。
                    # 老版本 session 的方法不收参数 ⇒ 退回无参调用（与上面
                    # getattr 同款兜底）。
                    stage = take(text) if take is not None else ""
                except TypeError:
                    stage = take() if take is not None else ""
                if stage:
                    sess.post_downstream(OmniDescription(
                        t=now, stage=stage, text=text, response_id=response_id,
                    ))
                else:
                    sess.post_downstream(OmniResponseDone(
                        t=now, response_id=response_id, text=text,
                    ))

        # ⚠️ 客户端传来的 system_prompt **优先于** config 默认值。
        #    早先这里只读 cfg，而 `hello["system_prompt"]` 那条路是个
        #    `pass` 空实现 —— 前端传了也没用。而且顺序本身也是错的：
        #    OmniClient 在这里创建，之后再想覆盖已经来不及了。
        omni_prompt = cfg.omni_system_prompt
        # ---- 描述模式下**换人设** ------------------------------------------ #
        # `ORCH_OMNI_DESCRIBE=1` 时 OmniLLM 不再是"对话方"，而是**描述助手**
        # （产出画面/语音描述给 Agent，见 `omni/describe.py`）。
        #
        # ⚠️ 只在 `downstream_mode == "omni"` 时换：那两个桩模式
        #    （asr/echo）根本不走 OmniLLM 的产出，换了也没用；`none` 同理。
        #
        # ⚠️⚠️ **描述模式下客户端不能覆盖人设**（与下面那条 else 相反）。
        #    这是**部署级**的决定：人设错了，模型会开始跟用户对话，而那段
        #    "回话"会被当作画面描述发给 Agent。web 前端传的永远是对话型
        #    prompt ⇒ 必须挡住并说出来，不能静默照用。
        if describe_on and cfg.downstream_mode == "omni":
            from orchestrator.omni.describe import (
                DESC_ONLY_DESCRIBE_SYSTEM_PROMPT, DESCRIBE_SYSTEM_PROMPT)
            # 优先级：显式覆盖 > desc-only（文本只说两行）> 8 键契约。
            # desc-only 要与 state head 同时开才成立（枚举槽位得有人答），
            # `session._desc_only` 里有同一条与门。
            if cfg.omni_describe_system_prompt:
                omni_prompt = cfg.omni_describe_system_prompt
            elif cfg.omni_text_desc_only and cfg.omni_state_head:
                omni_prompt = DESC_ONLY_DESCRIBE_SYSTEM_PROMPT
            else:
                omni_prompt = DESCRIBE_SYSTEM_PROMPT
            if hello and (hello.get("system_prompt") or "").strip():
                logger.warning(
                    "[%s] 描述模式生效（ORCH_OMNI_DESCRIBE=1）—— **忽略**客户端"
                    "传来的 system_prompt（%d 字）：人设由部署决定，否则模型会"
                    "跟用户对话、把回话当成画面描述发给 Agent",
                    sid, len(str(hello["system_prompt"]).strip()))
            logger.info("[%s] OmniLLM 人设 = 描述助手（%d 字）",
                        sid, len(omni_prompt))
        elif hello and (hello.get("system_prompt") or "").strip():
            omni_prompt = str(hello["system_prompt"]).strip()
            logger.info("[%s] OmniLLM 系统提示词被客户端覆盖（%d 字）",
                        sid, len(omni_prompt))
        sess.omni = OmniClient(
            cfg.omni_url, system_prompt=omni_prompt,
            on_event=on_omni_event, verify_ssl=cfg.verify_ssl,
            turn_trigger=cfg.omni_turn_trigger,
        )

    # ---- TTS ----
    if cfg.enable_tts:
        if getattr(cfg, "mock_tts", False):
            from orchestrator.tts.client import MockTtsClient
            sess.tts = MockTtsClient()
        else:
            from orchestrator.tts.client import TtsClient
            sess.tts = TtsClient(cfg.tts_host, cfg.tts_port,
                                 tts_type=cfg.tts_type,
                                 speaker_id=cfg.tts_speaker_id)

    # ---- 参考轨 ----
    # ⚠️ 这里**不再**装配 AcousticDelayTracker。D 是每台设备离线测一次的
    # 固定常量（见 config.aec_default_delay_ms 与 tests/measure_delay.py），
    # 运行时自适应已证实会在真机上被噪声假峰钉死并永久失效。
    # 估计器本身还在（orchestrator/tools/delay_estimate.py），供离线工具用。
    from orchestrator.audio.ref_track import RefTrack
    sess.ref_track = RefTrack()

    # ---- downstream ----
    # 三种形态，优先级从高到低：
    #   ① InteractionCore + Agent（决策权在 IC）
    #   ② PassthroughDownstream（OmniLLM 回复 / ASR 直通；也是 ① 的降级目标）
    #   ③ None（mode=none，什么都不做）
    from orchestrator.downstream.passthrough import PassthroughDownstream
    mode = cfg.downstream_mode
    sess.downstream = None
    if mode != "none":
        # 流式合成只在 omni 模式 + TTS 客户端支持时生效（见 PassthroughDownstream）
        streaming = bool(getattr(cfg, "tts_streaming", False)) and \
            mode == "omni" and \
            bool(getattr(sess.tts, "supports_streaming", False))

        ic_cfg = (hello or {}).get("ic") or {}
        ic_target = "inprocess"
        agent_target = str(ic_cfg.get("agent_grpc") or cfg.agent_grpc)
        ic_mode = cfg.ic_mode
        if ic_cfg.get("grpc") or ic_cfg.get("agent_url"):
            raise ValueError("ic.grpc/ic.agent_url are retired; use ic.agent_grpc for the independent Agent service")
        # ⚠️ `echo` 模式保持纯桩 —— test_duplex_sim 靠它起一个"永不 Speak"
        #    的服务再自己替换 downstream，不能被 IC 抢走。
        # 客户端可显式覆盖（`ic.enabled`）—— replay 的 --no-ic 走这条。
        ic_on = ic_cfg.get("enabled")
        ic_on = bool(cfg.interaction_enabled) if ic_on is None else bool(ic_on)
        want_ic = ic_on and mode != "echo"

        if not want_ic and describe_on:
            # ⚠️ 描述模式**依赖 IC** 提供两个触发点：全量描述挂 IC 的 GREET、
            #    增量滚动由 session 在 GREET 之后接管。没有 IC ⇒ 一个都不会
            #    发生：omni 被设成"描述助手"（不对话）却没人让它描述 ——
            #    现象是「能识别、什么都不产出」，而且**一声不响**地发生。
            logger.error(
                "[%s] ⚠️ 描述模式已开（ORCH_OMNI_DESCRIBE=1）但本会话**不走 IC**"
                "（interaction_enabled=%s mode=%s）—— 描述一次都不会触发。"
                "要么开 IC，要么设 ORCH_OMNI_DESCRIBE=0",
                sid, cfg.interaction_enabled, mode)

        if want_ic:
            from orchestrator.interaction import InteractionDownstream
            from orchestrator.protocol import IcDisplay

            def _on_ic_action(atype: str, sop, text, state=None) -> bool:
                """IC 的决策 → UI / replay。**含 LISTEN/WAIT/HOLD 这些常见态。**

                ``state`` 是这一拍的 session/person/speech/vision/agent/probes/meta。
                replay 把它写进 ``--ic-events-out``，viz 侧栏才有内容。

                **返回是否真的投递成功** —— 调用方（``_should_report``）只有在
                成功后才记「已上报」。否则这条动作就永远丢了（见下）。

                ⚠️ 早先注释写的是「只在非常见态回调」—— 那是**服务端提前
                return 造成的假象**，不是有意设计。缺少常见态会让 viz 的
                IC 时间轴断成一段一段，看不出 Policy 一直在等。

                下发频率由 ``InteractionDownstream`` 控制：**状态变化立刻发，
                不变则每 ``ORCH_IC_REPORT_S``（默认 10s）补一条心跳**。

                ⚠️⚠️ 用 ``critical=True`` 投递 —— **IC 动作不允许被丢**。
                `GREET`/`ANSWER` 这类动作**一瞬就过去**（下一拍就变 HOLD），
                丢了之后：
                  · 离线判题（D16/D18）只看客户端收到的 `ic` 消息 → 记成失败
                  · 而**播报其实正常发生了**（走 `_dispatch` → `Speak` → TTS
                    的另一条路）→ 现象是「喇叭响了、dump 里却没有 GREET」，
                    极难定位（实测踩过）。
                """
                blocks = state if isinstance(state, dict) else {}
                return sess._send_display(IcDisplay(
                    action=atype, sop=sop, text=text,
                    t_ms=int(sess.clock.seconds() * 1000),
                    session=blocks.get("session"),
                    person=blocks.get("person"),
                    speech=blocks.get("speech"),
                    vision=blocks.get("vision"),
                    agent=blocks.get("agent"),
                    probes=blocks.get("probes"),
                    turn=blocks.get("turn"),
                    meta=blocks.get("meta"),
                ), critical=True)

            ic_ds = InteractionDownstream(
                ic_target, agent_target, session_id=sid,
                on_action=_on_ic_action,
                report_interval_s=cfg.ic_report_interval_s,
                ic_mode=ic_mode,
                on_output=sess.execute_action,
                agent_mcp_servers=cfg.agent_mcp_servers,
                omni_describe=describe_on,
                omni_state=cfg.omni_state_head,
                state_conf_in_text=cfg.omni_state_conf_in_text,
                state_slots=cfg.omni_state_slots,
                perception_mode=sess.perception_mode)
            # ⚠️ 建连接**必须在这里**（不是 on_session_start）—— 连不上要
            #    立刻决定降级，而不是等会话跑起来才发现没有回复来源。
            if ic_ds.ic.connect():
                agent_error = await asyncio.to_thread(_probe_agent_grpc, agent_target)
                if agent_error:
                    logger.error(
                        "[%s] Agent gRPC 不可达（%s）：%s —— 会话仍会启动，"
                        "但本轮不会有 Agent 回复；下一次真实 ANSWER 会尝试重连。"
                        "请确认目标主机跑的是 AgentService/Interact（不是旧 IC 服务），"
                        "并用 ORCH_AGENT_GRPC 指向正确的 host:port。",
                        sid, agent_target, agent_error)
                ic_ds.agent.start()
                sess.downstream = ic_ds
                sess.interaction = ic_ds
                logger.info("[%s] IC + Agent 已接管（mode=%s ic=%s agent=%s）",
                            sid, ic_mode, ic_target, agent_target)
                if describe_on:
                    logger.info(
                        "[%s] VLM 描述已开："
                        "起点全量挂 IC 的 GREET（只发一次作背景），"
                        "之后每轮全量、断句点触发 + %.1fs 定时触发（%s）",
                        sid, cfg.omni_delta_interval_s,
                        "不看语音活动" if cfg.omni_delta_always else "仅静默时")
            else:
                # 降级：IC 不可用就回退 OmniLLM 回复。
                # ⚠️ 这条告警极其重要 —— 没有它，现象是"能识别、永远不回复"，
                #    与之前 OmniLLM 断线那个 bug 同一病理，极难排查。
                logger.warning(
                    "[%s] InteractionCore 不可用（%s：%s）"
                    "—— 降级为 OmniLLM 回复", sid, ic_target, ic_ds.ic.error)
                if describe_on:
                    # ⚠️⚠️ 这条必须刺眼。描述模式下 omni 的人设已经是"描述
                    #   助手"（不对话），而 IC 没了 ⇒ **没有任何东西会派
                    #   全量描述**（GREET 来自 IC），降级到的
                    #   `PassthroughDownstream` 又指望 omni 回复用户。
                    #    结果是「能识别、永远不回复」—— 与之前 OmniLLM 断线
                    #    那个 bug 同一病理，只看日志很难归因到 IC 上。
                    logger.error(
                        "[%s] ⚠️ 描述模式与 IC 降级**互相冲突**：omni 已被设成"
                        "描述助手（不对话），IC 又不可用 ⇒ 本轮会话**不会有人**"
                        "触发全量描述、也不会有回复。请恢复 IC，或设 "
                        "ORCH_OMNI_DESCRIBE=0 回到对话模式", sid)

        if sess.downstream is None:
            sess.downstream = PassthroughDownstream(
                mode=mode, streaming=streaming)
            if streaming:
                logger.info("TTS 流式合成已启用（LLM 文本 delta 边出边合成）")

    # ---- action 执行器 ----
    from orchestrator.actions.executor import ActionExecutor
    sess.executor = ActionExecutor(playback_delay_ms=cfg.playback_delay_ms)

    # ---- 人脸（阶段 4；默认关）----
    # 纯语音不初始化人脸：没有这路输入，装了也只会白跑模型。
    from orchestrator.perception import uses_face
    if cfg.enable_face and uses_face(sess.perception_mode):
        build_face(sess, cfg)

    return sess


def _preflight_remote_face(cfg: Settings) -> bool:
    """远端模式的预检：只打一次 ``GET /health``。

    ⚠️ **必须完全跳过** ``resolve_g1_root`` / ``pick_g1_lib`` / 模型文件 /
    人脸库检查 —— 那些资产在服务端，调用方一台机器上都不需要。
    这正是服务化的收益：105 从此不装 OpenCV、不编 `.so`。剩下唯一的
    风险是「服务没起来 / 地址配错」，所以这里只验这一件事。
    """
    import json
    import urllib.request

    url = cfg.face_service_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=2.0) as r:
            body = json.loads(r.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.error("人脸预检失败（远端模式 %s）：%s —— 会话将降级为无人脸",
                     cfg.face_service_url, exc)
        return False
    logger.info(
        "人脸预检通过（远端）: %s  sessions=%s/%s  ttl=%ss  enroll=%s",
        cfg.face_service_url, body.get("sessions"), body.get("max_sessions"),
        body.get("session_ttl_seconds"), body.get("allow_enroll"),
    )
    if cfg.face_pcm8:
        # 8PCM 门控只存在于 8768 那个变体上。地址指错（还指着 8767）时
        # 服务端会**忽略** pcm8 字段，看起来「能用」，其实门控没生效 ——
        # 这种静默降级必须在这里喊出来。
        logger.info("人脸 8PCM 门控 = 开：每次 detect 都会带 8 声道 PCM"
                    "（要求该地址是 8768 版本，否则该字段被忽略、退化为纯视觉）")
    if cfg.face_audio == "wav":
        # 8773 CAST-ASD 的契约：每次 detect 必须带 wav_base64/wav_timestamp_us。
        # 地址指错（还指着 8768/8769）时服务端要么忽略 wav 字段退化成
        # 纯视觉门控，要么直接 422 —— 两种都是静默降级，必须喊出来。
        contract = body.get("speaking_contract")
        fmt = body.get("input_audio_format")
        if contract != "joint-v1" or fmt != "wav_16k_int16":
            logger.error(
                "人脸 wav 模式预检失败：%s 的 speaking_contract=%r、"
                "input_audio_format=%r（要求 joint-v1 / wav_16k_int16）"
                "—— 该地址很可能不是 8773，唇动会退化",
                cfg.face_service_url, contract, fmt)
        else:
            logger.info("人脸 wav 门控 = 开：每次 detect 带「上次发送后累积的」"
                        "AEC 单声道 WAV（≤1s，随帧携带；8773 CAST-ASD，%s）",
                        body.get("model"))
    return True


def preflight_face(cfg: Settings) -> bool:
    """启动期人脸预检：只验证资产存在，**不加载模型/不 CDLL**（避免空跑占 GPU）。

    为什么需要：人脸是会话建立时才懒加载的，如果路径配错，服务能正常
    起来、直到第一个用户连进来才失败 —— 那是很差的失败模式。这里在
    启动时就把问题暴露出来。

    远端模式（``face_service_url`` 非空）走上面那个分支 —— 那边没有任何
    本地资产要验。
    """
    import os

    if cfg.face_service_url:
        return _preflight_remote_face(cfg)

    from orchestrator.face.g1face_provider import resolve_g1_root

    g1_root, how = resolve_g1_root(cfg)
    model_dir = cfg.face_model_dir or str(g1_root / "models")
    problems = []

    # ⚠️ 新增强制项：g1face 包本身。它缺失时是「import 就炸」，
    #    必须发生在启动期，而不是第一个用户连进来时。
    if not (g1_root / "g1face" / "__init__.py").is_file():
        problems.append(
            f"g1face 包不存在: {g1_root / 'g1face'}（来自 {how}）—— "
            f"同步 board-face-and-cloud-infer 仓库，或设 ORCH_G1_ROOT")
    # ⚠️ 用**同一个挑选器**，不要自己拼 lib/<arch>/ 路径：G1 里有好几份
    #    产物，按目录名挑会选到缺 opencv 或 ABI 太老的那份（已踩过）。
    #    这里真的 CDLL 一次，所以「预检通过」≈「装配一定能成」。
    from orchestrator.face.g1face_provider import pick_g1_lib
    lib, why = pick_g1_lib(g1_root, cfg.face_lib_path)
    if lib is None:
        problems.append(
            f"G1 库不可用（{why}）\n"
            f"    候选：{g1_root}/lib/*/libsdk_stream.so 与 {g1_root}/src/\n"
            f"    在**目标机器**上重编：cd G1 && bash build.sh"
            f"（注意编译机的 opencv 版本）")

    if not os.path.isdir(model_dir):
        problems.append(f"模型目录不存在: {model_dir}")
    else:
        # 检测/唇动三件套缺失 = 阻断；身份两件套缺失只降级（见下）
        need = ["blazeface.onnx", "face_landmarks_op12.onnx", "anchors_192_v5.bin"]
        miss = [n for n in need if not os.path.isfile(os.path.join(model_dir, n))]
        if miss:
            problems.append(f"缺模型文件: {miss}")

    # ---- 以下都只降级，不阻断 ----
    id_miss = []
    if cfg.face_identify:
        id_miss = [n for n in ("buffalo_l/w600k_r50.onnx", "buffalo_l/2d106det.onnx")
                   if not os.path.isfile(os.path.join(model_dir, n))]
        if id_miss:
            logger.warning("人脸：身份识别不可用（缺 %s）—— 只做检测/唇动/唤醒",
                           id_miss)
    else:
        logger.info("人脸：身份识别已关闭（ORCH_FACE_IDENTIFY=0）")
    db_ok = bool(cfg.face_db_path) and os.path.isfile(cfg.face_db_path)
    if not db_ok:
        # 不阻断：没有离线库仍可做检测/唇动/唤醒，只是不做身份识别
        logger.warning("人脸：离线库不可用（%s）—— 将只做检测/唇动/唤醒，"
                       "不做身份识别", cfg.face_db_path)

    if problems:
        for p in problems:
            logger.error("人脸预检失败: %s", p)
        logger.error("人脸已开启但预检不通过 —— **会话将降级为无人脸**")
        return False
    logger.info(
        "人脸预检通过: g1_root=%s（%s）  lib=%s  models=%s  db=%s  唤醒阈值=%dms",
        g1_root, how, os.path.basename(lib), model_dir,
        "可用" if db_ok else "不可用", cfg.face_wake_dwell_ms,
    )
    return True


def build_face(sess: OrchestratorSession, cfg: Settings) -> None:
    """装配人脸模块。任一前置缺失时**降级而非整体失败**。

    两种模式（由 ``cfg.face_service_url`` 选）：

      · **远端** —— HTTP 调 105 上的人脸服务。调用方不需要 .so / OpenCV /
        模型 / 人脸库。见 ``face/remote_provider.py``。
      · **本地** —— CDLL 直调 ``libsdk_stream.so``，沿用 G1 官方 ``g1face``
        包。设备端/机器人上延迟更低。见 ``face/g1face_provider.py``。

    两条路的 provider 接口一致，所以下面的 ``FaceWorker`` 装配**共用**。
    """
    from orchestrator.face.worker import FaceWorker

    if cfg.face_service_url:
        from orchestrator.face.remote_provider import RemoteFaceProvider
        try:
            provider = RemoteFaceProvider(
                cfg.face_service_url,
                session_id=sess.session_id,
                wake_dwell_ms=cfg.face_wake_dwell_ms,
                timeout_s=cfg.face_service_timeout_s,
                pcm8=cfg.face_pcm8,
                audio_mode=cfg.face_audio,
                wav_fallback=cfg.face_audio_fallback,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("远端人脸装配失败（%s: %s）—— 本会话降级为无人脸",
                         type(exc).__name__, exc)
            return
        logger.info("人脸模块已装配（远端 %s session=%s 唤醒阈值=%dms "
                    "音频=%s）", cfg.face_service_url, sess.session_id,
                    provider.wake_dwell_ms, provider.audio_mode)
    else:
        from orchestrator.face.g1face_provider import (G1FaceProvider,
                                                       resolve_g1_root)
        g1_root, how = resolve_g1_root(cfg)
        try:
            provider = G1FaceProvider(
                str(g1_root),
                model_dir=cfg.face_model_dir,
                lib_path=cfg.face_lib_path,
                db_path=cfg.face_db_path,
                identify=cfg.face_identify,
                no_enroll=cfg.face_no_enroll,
                threshold=cfg.face_threshold,
                wake_dwell_ms=cfg.face_wake_dwell_ms,
                debug=False,
            )
        except Exception as exc:  # noqa: BLE001
            # 降级而非整体失败 —— 会话照跑，只是没有人脸信号
            logger.error("人脸模块装配失败（%s: %s）—— 本会话降级为无人脸",
                         type(exc).__name__, exc)
            return
        logger.info("人脸模块已装配（g1_root=%s 来源=%s 身份识别=%s 唤醒阈值=%dms）",
                    g1_root, how, provider.available, provider.wake_dwell_ms)

    sess.face_worker = FaceWorker(
        provider,
        on_wake=sess._face_cb("wake"),
        on_lip=sess._face_cb("lip"),
        on_identity=sess._face_cb("identity"),
        on_obs=sess._face_cb("obs"),      # 每帧观测，供 UI 叠加
    )


# ====================================================================== #
#  WS 处理
# ====================================================================== #

async def handle_client(ws, cfg: Settings) -> None:
    """一条浏览器连接的完整生命周期。"""
    sid = uuid.uuid4().hex[:12]
    peer = getattr(ws, "remote_address", None)
    logger.info("[%s] 连接建立 peer=%s", sid, peer)
    t_connect = time.monotonic()

    # FastAPI 的 WebSocket 用 send_text/receive_text（不是 websockets 库的
    # send/recv）
    async def send_to_client(msg) -> None:
        await ws.send_text(to_json(msg))

    sess: Optional[OrchestratorSession] = None
    tasks: list = []
    try:
        # 第一条消息必须是 session.start
        first = await asyncio.wait_for(ws.receive_text(), timeout=15)
        hello = json.loads(first)
        if hello.get("type") != "session.start":
            await send_to_client(ErrorMsg(
                code="expect_session_start",
                message=f"首条消息必须是 session.start，收到 {hello.get('type')!r}",
            ))
            return

        sess = await build_session(sid, cfg, send_to_client, hello)
        identity = hello.get("identity", {}) or {}
        sess.config["identity"] = identity
        # 客户端能力位。有 ``playback_anchor`` 才会等浏览器的 armed 承诺
        # （精确落位）；没有则完全走原来的预测路径，零回归。
        sess.client_caps = set(hello.get("caps") or [])
        logger.info("[%s] 客户端能力: %s", sid,
                    sorted(sess.client_caps) or "（无 —— 参考轨将用预测落位）")
        # 前端可覆盖 AEC 模式（用户在 UI 上选）。
        # build_session 时还不知道用户的选择（hello 在这之后才读到），
        # 所以若模式从 browser 变成 service，这里补建 AEC 客户端。
        logger.info("[%s] session.start: aec_mode=%s 云端AEC=%s identity=%s",
                    sid, sess.aec_mode,
                    "已连" if sess.aec is not None else "未连",
                    sorted(identity.keys()))

        # 声学延迟初值：按设备标识查历史记录，冷启动即准
        # 优先用前端上报的设备键；没有就退化为"页面 + UA"的组合键
        client_key = str(
            identity.get("device_id")
            or identity.get("client_id")
            or hello.get("client_key")
            or "default"
        )
        seeded = int(hello.get("seeded_delay_samples") or 0)
        if seeded > 0 and sess.ref_track is not None:
            sess.ref_track.delay_samples = seeded
            sess.delay_source = "client"
            logger.info("[%s] 用前端上报的声学延迟 %d 采样", sid, seeded)
        else:
            sess.apply_delay_seed(client_key, DELAY_STORE)

        # system_prompt / asr 参数的客户端覆盖在 `build_session` 里就处理了
        # （必须在创建 OmniClient / AsrClient **之前**）—— 这里不再重复。

        # 连接外部服务
        if sess.aec is not None:
            await sess.aec.connect()
            # ASR 的时间戳原点 = 现在这一刻的会话采样位置
        if sess.asr is not None:
            await sess.asr.connect()
            sess.asr.stream_t0 = sess.clock.now()
        if sess.omni is not None:
            try:
                await sess.omni.connect()
            except Exception as exc:  # noqa: BLE001
                logger.error("[%s] OmniLLM 连接失败，降级为无 Omni: %s", sid, exc)
                sess.omni = None
        if sess.tts is not None:
            pass  # gRPC 懒连接

        await sess.start()
        REGISTRY.add(sid, sess)
        from orchestrator.metrics import GLOBAL
        GLOBAL.on_start()
        # 下发当前默认值供前端**预填输入框** —— 默认值只有一个真源
        # （config / 环境变量），客户端不自己写死。
        # ⚠️ 这里报的是**本会话实际生效**的值（含客户端刚覆盖的部分），
        #    这样"输入框里显示什么 = 真的在用什么"。
        _defaults: Dict[str, Any] = {
            "system_prompt": (sess.omni.system_prompt
                              if sess.omni is not None else ""),
        }
        if sess.asr is not None:
            from orchestrator.asr.client import AsrConfig as _AsrConfig
            _defaults["asr"] = {
                k: getattr(sess.asr.config, k)
                for k in _AsrConfig.CLIENT_OVERRIDABLE
            }
        # 客户端要不要在 audio 消息里带 8 声道原始 PCM：
        #   ① 人脸是 8PCM 门控（8768）—— 算法要；
        #   ② 本次会话要录制 —— 转储要（存 -raw8.flac）。
        # ``recording`` 在 build_session 里由 record_raw 决定，早于这里。
        _want_pcm8 = bool(cfg.face_pcm8
                          or (cfg.dump_pcm8 and sess.recording))
        await send_to_client(SessionReady(session_id=sid, defaults=_defaults,
                                          face_pcm8=bool(cfg.face_pcm8),
                                          want_pcm8=_want_pcm8,
                                          perception_mode=sess.perception_mode))

        # ---- 后台任务 ----
        # 注意：不用 create_task(name=...)，那是 Python 3.8+ 的 API
        if sess.aec is not None:
            tasks.append(asyncio.create_task(sess.run_aec_recv()))
            tasks.append(asyncio.create_task(sess.run_fanout()))
            # AEC 感知查询（snr_db / noise.burst 的唯一权威）。off 模式下
            # 这个协程立刻返回；服务端不支持时会打一行日志后退出。
            tasks.append(asyncio.create_task(sess.run_aec_perception()))
        if sess.asr is not None:
            tasks.append(asyncio.create_task(sess.run_asr_recv()))
        if sess.omni is not None:
            tasks.append(asyncio.create_task(sess.omni.recv_loop()))
        tasks.append(asyncio.create_task(sess.run_downstream()))
        tasks.append(asyncio.create_task(sess.run_display()))
        tasks.append(asyncio.create_task(sess.run_tick(cfg.tick_interval_s)))
        # 事件循环健康度探针：卡顿会让 ASR/人脸/Omni **同时**停摆，
        # 而那种情况下日志里什么都不会出现（打日志本身也要靠循环）。
        tasks.append(asyncio.create_task(sess._loop_lag_probe()))
        if sess.face_worker is not None:
            tasks.append(asyncio.create_task(sess.run_face_signals()))

        # ---- 主接收循环 ----
        # 收消息用独立 task + wait：这样「等消息」与「等会话结束」可以
        # 同时进行，drain 在后台跑时循环仍能察觉 sess.closed 退出。
        # （直接给 receive_text 加 timeout 会取消它，FastAPI 的 WS 状态
        # 可能因此不一致。）
        recv_msg = asyncio.create_task(ws.receive_text())
        try:
            while not sess.closed:
                done, _ = await asyncio.wait(
                    {recv_msg}, timeout=0.3, return_when=asyncio.FIRST_COMPLETED
                )
                if not done:
                    continue
                try:
                    raw = recv_msg.result()
                except Exception:  # noqa: BLE001 — 连接关闭
                    break
                recv_msg = asyncio.create_task(ws.receive_text())
                await dispatch(sess, json.loads(raw))
        finally:
            recv_msg.cancel()

    except asyncio.TimeoutError:
        logger.warning("[%s] 等待 session.start 超时", sid)
    except Exception as exc:  # noqa: BLE001
        logger.exception("[%s] 会话异常: %s", sid, exc)
        if sess is not None:
            sess.error = str(exc)
    finally:
        if sess is not None:
            # ⚠️ 客户端断开时本协程会被**取消**，而收尾需要几秒（等 ASR
            # 最终结果）。直接在 finally 里 await 会立刻撞上 CancelledError，
            # 表现为 uvicorn 的 ASGI 异常 + 尾部数据丢失。
            #
            # 正确做法：把「收尾 + 关闭」注册为**独立的后台任务**（不属于
            # 本协程），并放在 SHUTDOWN_TASKS 里持有引用 —— 这样它不随本
            # 协程被取消，异常也不会逃逸到 uvicorn。
            t = asyncio.ensure_future(_shutdown_session(sess, sid, cfg, tasks))
            SHUTDOWN_TASKS.add(t)
            t.add_done_callback(SHUTDOWN_TASKS.discard)
            # 给它一小段时间跑完（客户端正常断开时通常足够）；
            # 超时就不等了，后台继续。
            try:
                await asyncio.wait_for(asyncio.shield(t), timeout=0.05)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
            logger.info("[%s] 客户端断开（存活 %.1fs），收尾转入后台",
                        sid, time.monotonic() - t_connect)
            # ⚠️ **这里不摘会话** —— 摘除挪到 `_shutdown_session` 末尾了，
            #    否则收尾里的 `/v1/stop` 会 404（原因见那里）。
        else:
            # 装配中途失败，压根没建起会话 ⇒ 没有收尾任务会来摘，自己摘
            # （没 add 过也无害，`remove` 用的是 `pop(sid, None)`）。
            REGISTRY.remove(sid)
        # ⚠️ 后台任务的取消放在 _shutdown_session 里（drain 之后）——
        # drain 靠它们收尾部输出。这里不动它们。


def _decode_video_frame(sess: OrchestratorSession, msg_type: str,
                        msg: dict) -> Optional[bytes]:
    """按感知模式过滤并解码一帧；该丢就记一次统计并返回 None。

    ``video_face`` / ``video_omni`` 的闸与计数完全一样，抽在一处，
    避免改了一条漏另一条。
    """
    from orchestrator.perception import wants_video_message
    import base64
    if not wants_video_message(sess.perception_mode, msg_type):
        sess.stats["video_dropped_by_mode"] = (
            sess.stats.get("video_dropped_by_mode", 0) + 1)
        return None
    return base64.b64decode(msg.get("frame_base64", ""))


async def dispatch(sess: OrchestratorSession, msg: dict) -> None:
    """按消息类型分发。"""
    t = msg.get("type")
    if t == "audio":
        x = decode_audio_b64(msg.get("audio_base64", ""))
        # 可选 farend：多通道设备把本机播报的**回采**与 mic 成对送来
        # （同一帧切出，逐采样对齐）。有它就直接当 AEC 参考，D=0，
        # 不用服务端 TTS 参考轨，也不用测声学延迟。
        ref_b64 = msg.get("ref_base64") or ""
        ref = decode_audio_b64(ref_b64) if ref_b64 else None
        # 可选 8 声道 PCM：给 8768 的 8PCM 门控用（16k / int16 LE / ch0..ch7
        # 交错）。**原样字节**透传，不解交错 —— 多通道设备本来就有这 8 路，
        # 以前只是没发。客户端不发时行为完全不变。
        pcm8 = decode_pcm8_b64(msg.get("pcm8_base64") or "")
        # ctx_time/epoch 是浏览器 AudioContext 的锚点 —— 参考轨靠它做
        # 跨时钟域换算，缺了就只能退回预测落位（误差逐句变化）。
        await sess.on_audio(x, msg.get("t_ms", 0),
                            float(msg.get("ctx_time") or 0.0),
                            int(msg.get("epoch") or 0),
                            ref=ref, pcm8=pcm8)
    elif t == "video_face":
        raw = _decode_video_frame(sess, t, msg)
        if raw is None:
            return
        # ctx_time/epoch：帧的**精确**时刻。视频跑 25fps 而音频块只有 10fps，
        # 光靠 clock.now() 会让连续几帧拿到同一时刻（见 _frame_time_ms）。
        await sess.on_video_face(raw, msg.get("t_ms", 0),
                                 float(msg.get("ctx_time") or 0.0),
                                 int(msg.get("epoch") or 0))
    elif t == "video_omni":
        raw = _decode_video_frame(sess, t, msg)
        if raw is None:
            return
        await sess.on_video_omni(raw, msg.get("t_ms", 0))
    elif t == "client_stats":
        # 客户端每 5s 一条的采集健康度。现场没有 console —— 音频到底丢在
        # AlsaServer、主线程还是上行积压，只能靠这些数在服务端日志里判定：
        #   rtf < 1        ⇒ 单位墙钟采到的音频不足（ASR/唇动都在慢放）
        #   seq_gaps 涨    ⇒ AlsaServer → 浏览器 真丢帧
        #   ws_buffered 大 ⇒ 上行积压，音频排在视频帧后面一起迟到
        #   audio_only     ⇒ 视频已停，此时的 rtf 是"纯音频"的真实能力
        try:
            rtf = float(msg.get("rtf") or 0.0)
            rate = float(msg.get("chunk_rate") or 0.0)
            gaps = int(msg.get("seq_gaps") or 0)
            lag = int(msg.get("rx_lag_ms") or 0)
            sent = int(msg.get("frames_sent") or 0)
            skipped = int(msg.get("frames_skipped") or 0)
            buf = int(msg.get("ws_buffered") or 0)
            tick = int(msg.get("video_tick_ms") or 0)
            only = bool(msg.get("audio_only"))
            seen = int(msg.get("samples_seen") or 0)
        except (TypeError, ValueError):
            logger.debug("client_stats 字段非法：%r", msg)
            return
        logger.info(
            "[%s] 客户端统计: rtf=%.2f 块率=%.1f/s 丢帧=%d 滞后=%dms "
            "视频累计=%d(跳过%d, %dms/帧)%s 上行积压=%.0fKB 客户端采样=%d"
            "（服务端 clock=%.1fs）",
            sess.session_id, rtf, rate, gaps, lag, sent, skipped, tick,
            " [仅音频]" if only else "", buf / 1024.0, seen,
            sess.clock.seconds())
    elif t == "playback":
        # ⚠️ `sample_offset` 必须传下去 —— 它是前端报的「**实际播出**了
        # 多少采样」，是参考轨唯一可靠的观测值。早先这里漏传，服务端只能
        # 拿 `clock.now()` 猜，打断后新句往往已开始落位 → 猜错就切到新句。
        await sess.on_playback_receipt(
            msg.get("response_id", ""), msg.get("phase", "started"),
            float(msg.get("ctx_time", 0.0)), int(msg.get("seq", 0)),
            int(msg.get("sample_offset") or 0),
            start_ctx=float(msg.get("start_ctx") or 0.0),
            stop_ctx=float(msg.get("stop_ctx") or 0.0),
            epoch=int(msg.get("epoch") or 0),
        )
    elif t == "calibrate":
        await sess.start_calibration()
    elif t == "set_aec_mode":
        sess.set_aec_mode(str(msg.get("mode") or "browser"))
    elif t == "set_delay":
        sess.set_delay_ms(float(msg.get("delay_ms") or 0))
    elif t == "session.stop":
        # 客户端要求停止：先 drain 再 close（drain 会等 ASR 最终结果）。
        # 注意不能在 dispatch 里 await 太久 —— 主接收循环还等着收后续消息。
        # 所以 drain 在后台跑，主循环靠 sess.closed 退出。
        async def _stop():
            try:
                await asyncio.wait_for(sess.drain("client_stop"),
                                       timeout=20.0)
            except Exception:  # noqa: BLE001
                pass
            await sess.close("client_stop")
        sess._stop_task = asyncio.create_task(_stop())  # type: ignore[attr-defined]
    else:
        logger.debug("未知消息类型: %r", t)


# ====================================================================== #
#  FastAPI app
# ====================================================================== #

def _probe_agent_grpc(target: str, timeout: float = 2.0) -> Optional[str]:
    """探测独立 Agent 的 gRPC 端口（``ORCH_AGENT_GRPC``）。

    返回 ``None`` = 可连；否则返回错误串。

    只做 channel readiness，**不发任何 RPC** —— 不会替会话建流。Agent 断流
    本身是异步的（``AgentClient`` 会在下一次真实 ANSWER 时重建），没有这条
    日志时症状与 IC 积压那类问题一样：**能识别、有迎宾 TTS、没有 Agent 回复**。
    """
    try:
        import grpc
    except Exception as exc:  # pragma: no cover - 只在依赖缺失时走到
        return f"grpc 不可用: {exc}"
    channel = grpc.insecure_channel(target)
    try:
        grpc.channel_ready_future(channel).result(timeout=timeout)
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    finally:
        channel.close()


def create_app(cfg: Settings):
    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="Orchestrator", version="0.1.0")

    # 静态前端：复用 MiniCPM-o-Demo 的 static/ 目录（采集 worklet、
    # 播放器、duplex-utils 都在那里），Orchestrator 只需多提供自己的
    # 会话客户端与验证页。路径与本仓库既有约定一致（/static/...）。
    static_dir = Path(__file__).resolve().parents[1] / "static"
    if static_dir.is_dir():
        # ⚠️⚠️ **前端一律不缓存**（`no-store`）。这条**必须保留**。
        #
        # 没有它时浏览器走**启发式缓存**（按 Last-Modified 推算），安卓的
        # Edge/WebView 尤其顽固：**普通刷新（F5）拿到的还是旧页面**。
        # 实测踩过**两次**，第二次的教训尤其贵：
        #     部署了新的抓帧逻辑（单路 1280×720 + record_raw 开关），
        #     设备上却还在跑旧页面 —— 表现为 `G1 输入帧尺寸: 640x360`、
        #     帧大小 30KB（旧 q0.5）、10fps，而且 `record_raw` 压根没上报，
        #     于是原始视频转储**整个不启动**，日志里一行都没有。排查半天，
        #     结论是"页面根本没换"。
        # 这是**开发/验证页**，静态资源很小（一个 HTML + 几个小 JS），
        # 不缓存的代价（每次重下几十 KB）远小于"改了不生效"的排查成本。
        class _NoCacheStatic(StaticFiles):
            def file_response(self, *args, **kwargs):  # type: ignore[override]
                resp = super().file_response(*args, **kwargs)
                resp.headers["Cache-Control"] = "no-store, must-revalidate"
                return resp

        app.mount("/static", _NoCacheStatic(directory=str(static_dir)),
                  name="static")

        @app.get("/")
        async def index():
            from fastapi.responses import FileResponse
            page = static_dir / "orchestrator-test.html"
            if page.is_file():
                return FileResponse(str(page),
                                    headers={"Cache-Control":
                                             "no-store, must-revalidate"})
            return {"service": "orchestrator",
                    "hint": "static/orchestrator-test.html 不存在"}

    # ------------------------------------------------------------------ #
    #  Agent 回调：TTS 播报（InteractionCore + Agent 链路的**回程**）
    # ------------------------------------------------------------------ #
    #
    # PRD §2.8：TTS 是唯一开口通道，Agent 生成回复后直接把文本送进来。
    # 这两个接口**不产生任何新逻辑** —— 只是把文本转成既有的 `Speak`
    # action 投进下游队列，后面的 TTS / 参考轨 / 播放回执全部复用。
    #
    # ⚠️ **会话级接口**：必须指明是哪一路会话（`X-Session-Id` 头或
    #    `?session_id=`）。找不到就 404 —— 不能静默丢弃（Agent 会以为播了）。

    def _find_session(req) -> Optional[OrchestratorSession]:
        sid = (req.headers.get("x-session-id")
               or req.query_params.get("session_id") or "")
        # ⚠️ **诊断日志：Agent 到底有没有带 session 标识**。
        #
        # 为什么需要它：多会话并发时「回复会不会串到别的会话」**完全取决于
        # Agent 回调时有没有带 `X-Session-Id`**（见下面 `_find_session` 的
        # 匹配规则）。而 Agent Platform 是外部服务、源码不在本仓库，
        # 我们只能从**进来的请求**上观察它到底传了什么。
        #
        # 看日志的方式：
        #   · 有 session=xxxx 且命中 → 精确路由，并发安全
        #   · session=（空）          → 走"唯一活跃会话"兜底；
        #                               **多会话并存时会 404**（回复丢失）
        #   · session=xxxx 但没命中    → Agent 传的值与本服务的不一致
        #                              （很可能它用的是别的 id 口径）
        active = list(REGISTRY.sessions.keys())
        hit = bool(sid) and sid in REGISTRY.sessions
        logger.info("[speak] 来自 %s：X-Session-Id=%r ?session_id=%r "
                    "→ %s（本机活跃会话 %d 个：%s）",
                    getattr(req.client, "host", "?") if req.client else "?",
                    req.headers.get("x-session-id"),
                    req.query_params.get("session_id"),
                    "命中" if hit else ("空-唯一会话兜底"
                                        if not sid and len(active) == 1
                                        else "**未命中**"),
                    len(active),
                    ",".join(s[:8] for s in active[:4]) or "无")
        if hit:
            return REGISTRY.sessions[sid]
        # 没指定就取唯一活跃会话（单会话部署的便利路径）
        if not sid and len(REGISTRY.sessions) == 1:
            return next(iter(REGISTRY.sessions.values()))
        return None

    def _queue_speak(sess: OrchestratorSession, act,
                     count_speak: bool = True) -> None:
        """把 action 交给执行器。

        ⚠️ **不能投 ``sess._down_q``** —— 那个队列装的是"发给 downstream 的
        **事件**"，由 ``run_downstream`` 消费后调 ``downstream.on_event``。
        把 ``Speak``（一个 **action**）投进去，会被当成事件解析然后忽略，
        现象是接口返回 ``ok:true`` 但**永远不出声**（实测踩过）。

        正确路径是 ``execute_action`` —— 但它会 ``await``（走 TTS），
        所以**不能在这里直接 await**（会阻塞 HTTP 响应，且我们可能不在
        session 的 event loop 上下文里）。用 ``create_task`` 异步执行。
        """
        async def _do():
            try:
                await sess.execute_action(act)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[%s] Agent 播报执行失败: %s", sess.session_id, exc)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("[%s] 无运行中的 event loop，播报被丢弃", sess.session_id)
            return
        if count_speak:
            sess.stats["agent_speaks"] = sess.stats.get("agent_speaks", 0) + 1
        t = loop.create_task(_do())
        # ⚠️ 记下 task 并挂回调 —— `create_task` 的异常**不会**自动冒出来
        #    （除非被 await）。早先没挂，`_do` 里若抛在 logger 之前/之外
        #    就完全静默，表现为"日志说接收了、但 TTS 一次没调"。
        t.add_done_callback(lambda fut: (
            logger.warning("[%s] 播报任务异常: %s", sess.session_id, fut.exception())
            if fut.exception() else None))
        logger.info("[%s] 播报任务已排入 event loop（loop=%s）",
                    sess.session_id, id(loop))

    @app.post("/v1/speak")
    async def speak(request: Request):
        """整段播报：Agent 把一条完整回复文本送进来。

        Agent 侧调用示例见 ``orchestrator/README.md`` 的「Agent 接入」一节。
        """
        body = await request.json()
        text = str(body.get("text") or "").strip()
        sess = _find_session(request)
        if sess is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "error": "找不到活跃会话"
                         "（请在 X-Session-Id 头或 ?session_id= 里指明）"})
        if not text:
            return {"ok": False, "error": "text 为空，未播报"}
        # interrupt：先掐掉当前这句，再播新的
        if body.get("interrupt"):
            _queue_speak(sess, Cancel(reason="agent_speak"))
        from orchestrator.downstream.interface import Speak as SpeakAction
        prompt = bool(body.get("prompt"))
        _queue_speak(sess, SpeakAction(
            text=text,
            tts_type=str(body.get("tts_type") or "mltts"),
            speaker_id=body.get("speaker_id"),
            prompt=prompt,
        ))
        logger.info("[%s] Agent 播报（%d 字，interrupt=%s，prompt=%s）: %s",
                    sess.session_id, len(text), bool(body.get("interrupt")),
                    prompt, text[:40])
        return {"ok": True, "session_id": sess.session_id}

    @app.post("/v1/speak/stream")
    async def speak_stream(request: Request):
        """流式播报：Agent 边生成边推片段（首声更早）。

        ⚠️ 同一轮的 ``stream_id`` 必须**唯一且稳定** —— 变了会被当成新的一轮
        （常量 stream_id 会导致第二轮被吞进上一轮的流，踩过这个坑）。
        最后一片传 ``is_final: true`` 收尾。
        """
        body = await request.json()
        sid = str(body.get("stream_id") or "").strip()
        sess = _find_session(request)
        if sess is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "error": "找不到活跃会话"
                         "（请在 X-Session-Id 头或 ?session_id= 里指明）"})
        if not sid:
            return {"ok": False, "error": "stream_id 必填（同一轮内保持不变）"}
        from orchestrator.downstream.interface import Speak as SpeakAction
        text = str(body.get("text") or "")
        is_final = bool(body.get("is_final"))
        if text or is_final:
            _queue_speak(sess, SpeakAction(
                text=text, stream_id=sid, is_final=is_final,
                tts_type=str(body.get("tts_type") or "mltts"),
                speaker_id=body.get("speaker_id"),
            ))
        if is_final:
            logger.info("[%s] Agent 流式播报收尾 stream_id=%s",
                        sess.session_id, sid)
        return {"ok": True, "session_id": sess.session_id}

    @app.post("/v1/stop")
    async def stop(request: Request):
        """**立刻停掉当前播报** —— 不管这条播报是谁排的。

        InteractionCore 的 ``ExpressionSink.stop()`` 调这里（Policy 判
        ``YIELD`` 抢话 / ``END`` 收尾时）。

        ⚠️ 与 ``/v1/speak`` 的 ``interrupt:true`` **不是一回事**：
        那个是"我要播新的了，先把旧的掐掉"，**只有发起方自己会用**；
        这个是"谁在播都给我停" —— 因为 IC 判的是**表达层事实**（用户
        抢话了 / 会话该收尾了），它不关心、也无从知道当前这句文本来自
        IC 模板还是 Agent 的回复。

        执行的是既有的 ``Cancel`` 链路（原子做三件事）：掐断浏览器播放 →
        按实际播出点截断参考轨 → 停 TTS 流。同时报 ``playback_active=False``
        （打断是**动作**不是观察，不必等浏览器回执）。
        """
        body = {}
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            pass          # body 可选：不带也照样停
        sess = _find_session(request)
        if sess is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "error": "找不到活跃会话"
                         "（请在 X-Session-Id 头或 ?session_id= 里指明）"})
        reason = str(body.get("reason") or "ic_stop")
        _queue_speak(sess, Cancel(reason=reason))
        logger.info("[%s] 外部请求停止播报（reason=%s）—— 掐断当前播报"
                    "（来源不问：IC 模板与 Agent 回复一视同仁）",
                    sess.session_id, reason)
        return {"ok": True, "session_id": sess.session_id, "reason": reason}

    @app.post("/v1/ic/greet")
    async def ic_greet(request: Request):
        """**外部服务请求一次欢迎**（纯语音专用）。

        纯语音没有自动欢迎：没有人脸在场证据，IC 不会自己开口。外部服务
        （取号机、闸机、导览屏……）在识别到访客后调这里。

        返回 ``status``：
          · ``accepted`` —— 现在就执行（下一拍 IC 出 GREET）
          · ``deferred`` —— 正在播报 / 用户正在说，排队；约 10 秒没轮到就丢弃
          · ``ignored``  —— 模式不支持 / IC 不可用

        话术复用既有的 15（通用）/ 16（带称呼），不新增编号。
        """
        body = {}
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            pass
        sess = _find_session(request)
        if sess is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "status": "ignored",
                         "error": "找不到活跃会话"})
        from orchestrator.interaction.inprocess import greet_supported

        if not greet_supported(sess.perception_mode):
            return JSONResponse(
                status_code=409,
                content={"ok": False, "status": "ignored",
                         "reason": "mode_unsupported",
                         "perception_mode": sess.perception_mode,
                         "error": f"感知模式 {sess.perception_mode} 不支持"
                                  "外部请求欢迎（只有 voice_only 支持）",
                         "session_id": sess.session_id})
        ic = getattr(getattr(sess, "interaction", None), "ic", None)
        if ic is None:
            return JSONResponse(
                status_code=503,
                content={"ok": False, "status": "ignored", "reason": "ic_unavailable",
                         "error": "本会话没有 IC（降级为直通模式）",
                         "session_id": sess.session_id})
        status = ic.request_greet(
            display_name=body.get("display_name"),
            identity_id=body.get("identity_id"),
            reason=body.get("reason"),
        )
        if status == "ignored":
            return JSONResponse(
                status_code=503,
                content={"ok": False, "status": "ignored", "reason": "ic_unavailable",
                         "error": "IC 不接受请求欢迎（未连接或版本过旧）",
                         "session_id": sess.session_id})
        logger.info("[%s] 外部请求欢迎：%s（%s）", sess.session_id, status,
                    body.get("display_name") or "未带称呼")
        return {"ok": True, "status": status, "session_id": sess.session_id,
                "perception_mode": sess.perception_mode}

    # ---- 软打断：暂停 / 续播 ------------------------------------------- #
    #
    # 与 `/v1/stop` 的硬中断配对使用。IC 判「用户可能只是插了一嘴」时：
    #
    #     POST /v1/tts/pause                  ← 先挂起
    #     POST /v1/speak  {prompt: true}      ← 播「误打断」话术（不碰暂停的内容）
    #     POST /v1/tts/resume                 ← 把原来那句接回来
    #
    # ⚠️ `/v1/tts/pause` 之后**不要**再发普通 `/v1/speak` —— 那会把暂停的那轮
    #    当成"被取代"丢掉。要插话术就必须带 `prompt: true`。
    # ⚠️ 判错了（用户是真的在说）就发 `/v1/stop`，封存的内容会被一并丢弃。

    def _fade_ms_of(body: dict, env_key: str, default: float) -> float:
        """取淡出/淡入时长：请求体 ``fade_ms`` 优先，否则环境变量。

        ``fade_ms<=0`` = 关掉渐变（老行为：立刻停稳 / 立刻回到原音量）。
        上限 5s —— 再长就不是"软打断"而是"渐渐消失"了。
        """
        v = body.get("fade_ms")
        if v is None:
            v = os.environ.get(env_key, default)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = default
        return max(0.0, min(5000.0, v))

    # `/v1/pause`、`/v1/resume` 是 **IC P05 的 ExpressionSink 用的路径**
    # （`runtime.py` 里 `pause()`/`resume()` 直接 POST 这两个）。
    # 与 `/v1/tts/pause` 是同一条处理逻辑 —— 两个路径都留着，IC 版本不用改。
    @app.post("/v1/tts/pause")
    @app.post("/v1/pause")
    async def tts_pause(request: Request):
        """**暂停**当前播报（软打断）。可从 ``/v1/tts/resume`` 回来。

        ``fade_ms``（默认 ``ORCH_TTS_PAUSE_FADE_MS`` = 1000）是**淡出**时长：
        播放**不会立刻断**，而是在这段时间里把音量渐渐降到 0，淡完才真正
        停稳 —— 给用户"声音慢慢退出去"的感觉。淡出结束回执才回来，所以
        真正的暂停结果比请求晚 ``fade_ms``。

        返回的是「请求已受理」——真正的暂停结果是异步的（要等浏览器回
        ``paused`` 回执、参考轨裁剪完）。当前没有在播的回复时也返回
        ``ok:true``（幂等，IC 不必先查状态）。
        """
        body = {}
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            pass          # body 可选
        sess = _find_session(request)
        if sess is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "error": "找不到活跃会话"
                         "（请在 X-Session-Id 头或 ?session_id= 里指明）"})
        from orchestrator.downstream.interface import PauseTts
        reason = str(body.get("reason") or "ic_pause")
        fade_ms = _fade_ms_of(body, "ORCH_TTS_PAUSE_FADE_MS", 1000.0)
        _queue_speak(sess, PauseTts(reason=reason, fade_ms=fade_ms),
                     count_speak=False)
        logger.info("[%s] 外部请求**暂停**播报（reason=%s，淡出 %.0fms）—— "
                    "软打断，等 /v1/tts/resume 接回来",
                    sess.session_id, reason, fade_ms)
        return {"ok": True, "session_id": sess.session_id, "reason": reason,
                "fade_ms": fade_ms}

    @app.post("/v1/tts/resume")
    @app.post("/v1/resume")
    async def tts_resume(request: Request):
        """**续播**：把上次 ``/v1/tts/pause`` 挂起的那一轮接回来。

        ``fade_ms``（默认 ``ORCH_TTS_RESUME_FADE_MS`` = 300）是接回来时的
        **淡入**时长 —— 从 0 渐强，避免"啪"一下弹回原音量。
        """
        body = {}
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            pass
        sess = _find_session(request)
        if sess is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "error": "找不到活跃会话"
                         "（请在 X-Session-Id 头或 ?session_id= 里指明）"})
        from orchestrator.downstream.interface import ResumeTts
        reason = str(body.get("reason") or "ic_resume")
        fade_ms = _fade_ms_of(body, "ORCH_TTS_RESUME_FADE_MS", 300.0)
        _queue_speak(sess, ResumeTts(reason=reason, fade_ms=fade_ms),
                     count_speak=False)
        logger.info("[%s] 外部请求**续播**（reason=%s，淡入 %.0fms）—— "
                    "接回暂停的那一轮", sess.session_id, reason, fade_ms)
        return {"ok": True, "session_id": sess.session_id, "reason": reason,
                "fade_ms": fade_ms}

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "active_sessions": len(REGISTRY.sessions)}

    @app.get("/stats")
    async def stats():
        return REGISTRY.stats()

    @app.get("/metrics")
    async def metrics_endpoint():
        """指标导出。生产可接 Prometheus 抓取，或供人工排查。"""
        from orchestrator.metrics import GLOBAL
        return {
            "global": GLOBAL.snapshot(),
            "active": REGISTRY.stats(),
        }

    # 注意：参数**不能**写字符串注解 —— 旧版 FastAPI（0.88）会把它当成
    # 查询参数去解析，握手直接 403。直接用真实类型。
    @app.websocket("/v1/orchestrator")
    async def orchestrator_ws(ws: WebSocket):
        await ws.accept()
        await handle_client(ws, cfg)

    # 独立的延迟校准通道 —— **不需要建立完整会话**。
    # 校准只要"播一段已知音频 + 收麦克风 + 算互相关"，不需要
    # ASR/OmniLLM/TTS，走完整会话既慢又强迫用户先"开始会话"。
    @app.websocket("/v1/calibrate")
    async def calibrate_ws(ws: WebSocket):
        await ws.accept()
        from orchestrator.calibrate_endpoint import handle_calibrate_ws
        await handle_calibrate_ws(ws, cfg)

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Orchestrator WS 服务")
    p.add_argument("--host", default=Settings.host)
    p.add_argument("--port", type=int, default=Settings.port)
    p.add_argument("--downstream-mode", default=None,
                   choices=["asr", "omni", "echo", "none"])
    p.add_argument("--no-aec", action="store_true")
    p.add_argument("--no-asr", action="store_true")
    p.add_argument("--no-omni", action="store_true")
    p.add_argument("--no-tts", action="store_true")
    p.add_argument("--mock-tts", action="store_true",
                   help="用本地正弦代替 TTS 服务（离线验证链路）")
    p.add_argument("--log-level", default="info")
    # ---- HTTPS ----
    # ⚠️ 浏览器只在**安全上下文**里给 `getUserMedia`（麦克风/摄像头）：
    #    https:// 或 localhost。用 http:// + 局域网 IP 打开时，
    #    `navigator.mediaDevices` 直接是 undefined，页面根本采不到音视频。
    #    所以要用真设备采集就必须走 HTTPS。
    p.add_argument("--ssl-cert", default="",
                   help="HTTPS 证书（.pem）。与 --ssl-key 一起给才生效")
    p.add_argument("--ssl-key", default="",
                   help="HTTPS 私钥（.pem）")
    args = p.parse_args()

    logging.getLogger().setLevel(getattr(logging, args.log_level.upper()))

    cfg = Settings.from_env()
    cfg.host, cfg.port = args.host, args.port
    if args.downstream_mode:
        cfg.downstream_mode = args.downstream_mode
    cfg.enable_aec = not args.no_aec
    cfg.enable_asr = not args.no_asr
    cfg.enable_omni = not args.no_omni
    cfg.enable_tts = not args.no_tts
    cfg.mock_tts = args.mock_tts  # type: ignore[attr-defined]
    if args.mock_tts:
        logger.info("使用 MockTtsClient（本地正弦，不连 TTS 服务）")

    # 启动期能力清单 —— 让"服务起来了"与"功能真的可用"区分开
    logger.info(
        "能力: aec=%s asr=%s omni=%s omni_vision=%s tts=%s face=%s downstream=%s",
        cfg.enable_aec, cfg.enable_asr, cfg.enable_omni,
        cfg.enable_omni and cfg.omni_vision, cfg.enable_tts,
        cfg.enable_face, cfg.downstream_mode,
    )
    if cfg.enable_omni and cfg.omni_describe and not cfg.omni_vision:
        # 不发帧 ⇒ `last_frame_at` 永远不变 ⇒ 帧新鲜度闸会**永久**压住描述。
        # 这是个只在功能上"静默"的冲突：会话能跑、ASR 能识别、Agent 有回复，
        # 但 VLM 那 8 个字段一个都不会出现。必须刺眼地说出来。
        logger.warning(
            "⚠️ ORCH_OMNI_DESCRIBE=1 但 ORCH_OMNI_VISION=0：一个视频帧都不会"
            "发给 Omni ⇒ 帧新鲜度闸（ORCH_OMNI_DESC_STALE_S）会永久压住描述，"
            "VLM 状态**永远不会产出**。要么设 ORCH_OMNI_VISION=1，"
            "要么设 ORCH_OMNI_DESCRIBE=0"
        )
    if cfg.enable_face:
        preflight_face(cfg)

    # 判断服务是三种感知模式的硬依赖：不可用就别启动，别跑成「能识别、不回复」。
    from orchestrator.startup import StartupError, run_startup_checks
    try:
        run_startup_checks()
    except StartupError as exc:
        logger.error("启动中止：%s", exc)
        raise SystemExit(2) from exc

    app = create_app(cfg)

    import uvicorn
    ssl_kw = {}
    if args.ssl_cert or args.ssl_key:
        if not (args.ssl_cert and args.ssl_key):
            p.error("--ssl-cert 与 --ssl-key 必须成对给出")
        for path in (args.ssl_cert, args.ssl_key):
            if not os.path.isfile(path):
                p.error(f"证书文件不存在: {path}")
        ssl_kw = {"ssl_certfile": args.ssl_cert, "ssl_keyfile": args.ssl_key}
        logger.info("HTTPS 已启用：https://%s:%s（ws 自动升级为 wss）",
                    cfg.host, cfg.port)
    else:
        # ⚠️ 明确提醒：http + 非 localhost 时浏览器**不给麦克风/摄像头**，
        #    而这正是本服务最常见的用法（局域网里用另一台机器打开页面）。
        logger.warning(
            "未启用 HTTPS —— 从别的机器用 http://%s:%s 打开时，"
            "浏览器不会给麦克风/摄像头权限（需 --ssl-cert/--ssl-key）",
            cfg.host, cfg.port)

    uvicorn.run(app, host=cfg.host, port=cfg.port,
                log_level=args.log_level, **ssl_kw)


if __name__ == "__main__":
    main()
