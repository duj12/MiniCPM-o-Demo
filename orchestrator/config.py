"""Orchestrator 配置。

所有外部服务地址走配置，便于在不同环境切换（开发机 / 106 / 生产）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# 这里**不导入** InteractionCore：配置是叶子模块，导入它不应连带拉起整个
# IC 运行时（policy / runtime / numpy…）。模式定义在
# ``orchestrator.perception``，归一时按需延迟导入。

# ---------------- 外部服务默认地址（阶段 0 实测确认） ---------------- #

# AEC：speech_frontend 的 /ws/asr_frontend
DEFAULT_AEC_URL = "ws://192.168.88.253:30255/ws/asr_frontend"
# ASR：Fun-ASR 协议
DEFAULT_ASR_URL = "ws://192.168.88.101:31366"
# TTS：gRPC
DEFAULT_TTS_HOST = "192.168.88.253"
DEFAULT_TTS_PORT = 31058
# OmniLLM：MiniCPM-o-Demo gateway
DEFAULT_OMNI_URL = "wss://127.0.0.1:8006/v1/realtime?mode=video"


@dataclass
class Settings:
    """运行配置。环境变量优先，其次是这里的默认值。"""

    # 监听
    host: str = "0.0.0.0"
    port: int = 8100

    # 外部服务
    aec_url: str = field(default_factory=lambda: os.environ.get(
        "ORCH_AEC_URL", DEFAULT_AEC_URL))
    asr_url: str = field(default_factory=lambda: os.environ.get(
        "ORCH_ASR_URL", DEFAULT_ASR_URL))
    tts_host: str = field(default_factory=lambda: os.environ.get(
        "ORCH_TTS_HOST", DEFAULT_TTS_HOST))
    tts_port: int = field(default_factory=lambda: int(os.environ.get(
        "ORCH_TTS_PORT", str(DEFAULT_TTS_PORT))))
    omni_url: str = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_URL", DEFAULT_OMNI_URL))

    # 功能开关（便于分阶段验证/降级）
    enable_aec: bool = True
    enable_asr: bool = True
    enable_omni: bool = True
    enable_tts: bool = True
    enable_face: bool = False        # 阶段 4 后开启
    verify_ssl: bool = False         # gateway 用自签证书

    # ASR 感知（语种/情绪/事件/SNR/突发噪声/交叠）总开关，默认开。
    # 关掉后服务端 ``state`` 回到原来的 5 个字段，也不再跑感知推理。
    # ``ORCH_ASR_PERCEPTION=0`` 关。
    asr_perception: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_ASR_PERCEPTION", "1").strip().lower() not in
        ("0", "false", "off", "no"))

    # AEC 感知（``snr_db`` / ``noise.burst``）来源开关：
    #   "off"    —— 不向 AEC 服务开感知，这两个值继续用 ASR 的（改动前行为）；
    #   "shadow" —— 照常查询并打日志，**不覆盖** ASR 的值（灰度对照）；
    #   "apply"  —— 用 AEC 在**原始近端**上算的值覆盖 ASR 的（ASR 吃的是
    #               SE 之后的音频，真实噪声已被抹掉）。
    # 只覆盖这两项：``floor_dbfs`` / 交叠 / 语种情绪事件仍只有 ASR 有真值。
    aec_perception: str = field(default_factory=lambda: str(os.environ.get(
        "ORCH_AEC_PERCEPTION", "apply")).strip().lower())

    # ---- 回声消除模式（可被前端 session.start 覆盖）----
    #   "browser" —— 浏览器原生 AEC（getUserMedia 的 echoCancellation）。
    #                在设备侧工作，**不受网络延迟影响**；不连云端 AEC，
    #                省一次云往返。
    #   "service" —— 云端算法 AEC。需要参考轨按声学延迟 D 预对齐
    #                （本模块自适应测量）；实测抑制 9~11dB，弱于浏览器
    #                原生，但可验证算法链路。
    #   "off"     —— 都不做。
    # 默认 service：音频端点用云端算法 AEC（需延迟校准，见 /v1/calibrate）。
    # 若该服务不可用或延迟过大，前端可切到 browser。
    # ⚠️ 默认 **browser**（浏览器原生 AEC）：开箱可用，不依赖离线实测的 D。
    #    算法服务 AEC 需要外放 + 每台设备离线测一次 D
    #    （测法见 README「声学延迟 D 必须准到 ±5ms」一节），
    #    当作默认值会让"刚跑起来"的会话回声消不掉 —— 实测 D=250 这种占位值
    #    抑制只有 0.3dB，等于不工作。
    aec_mode: str = field(default_factory=lambda: os.environ.get(
        "ORCH_AEC_MODE", "browser"))

    # 声学延迟 D（毫秒）—— **每台设备一个固定常量**，离线测一次。
    #
    # 为什么是常量而不是运行时自适应：AEC 的容忍窗只有 ±5ms，而自适应
    # 估计器在真机（iPhone）上收敛不了（峰比恒 ≈1.0）；更糟的是它一旦被
    # 单个噪声峰钉死在错值上就**永久失效** —— 表现为"长回复好好地说着，
    # 突然就无法打断、开始识别自己说的话了"。
    #
    # 现在 D 的语义变干净了：参考轨的落位时刻来自浏览器的 armed 承诺
    # （精确），所以 D **只剩**「扬声器→麦克风的物理延迟 + 设备音频 I/O
    # 缓冲」这一小块 —— 网络往返、浏览器主线程抖动、mic 在途积压全部不再
    # 计入。这是一个真正的设备常量。
    #
    # 测法：开着 ORCH_DUMP_AUDIO 跑一轮真实会话，然后
    #     python -m orchestrator.tests.measure_delay \
    #         --raw8 <前缀>-<sid>-raw8.flac \
    #         --verify-url ws://192.168.88.253:30255/ws/asr_frontend
    # 结果写进 ORCH_AEC_DEFAULT_DELAY_MS（或按设备存进 DelayStore）。
    #
    # ⚠️ 250 是**未测量时的占位值**，不是可用值 —— 它会让算法 AEC 基本
    #    不生效（实测抑制 0.3dB）。请以实测值为准。
    aec_default_delay_ms: float = field(default_factory=lambda: float(
        os.environ.get("ORCH_AEC_DEFAULT_DELAY_MS", "250")))
    # 延迟记录持久化路径
    delay_store_path: Optional[str] = field(default_factory=lambda:
        os.environ.get("ORCH_DELAY_STORE"))

    # downstream 桩模式：asr | omni | echo | none
    downstream_mode: str = "omni"

    # Per-session local IC; the host owns independent Agent gRPC and real output.
    interaction_enabled: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_INTERACTION", "1").lower() not in ("0", "false", "off", ""))
    ic_mode: str = field(default_factory=lambda: os.environ.get(
        "ORCH_IC_MODE", "inprocess"))
    agent_grpc: str = field(default_factory=lambda: os.environ.get(
        "ORCH_AGENT_GRPC", "127.0.0.1:50051"))
    agent_mcp_servers: list = field(default_factory=list)
    ic_report_interval_s: float = field(default_factory=lambda: float(
        os.environ.get("ORCH_IC_REPORT_S", "10")))
    #: 感知模式：full / face_voice / voice_only。环境变量优先于客户端声明。
    #: **未设置时留空**，由 ``resolve_perception_mode`` 采用客户端声明、
    #: 再退到 full。默认写 "full" 会把「没设」伪装成「运维显式覆盖」，让
    #: 终端声明永远失效（2026-11-20 验收时纯语音回放全部被判成 full）。
    perception_mode: str = field(default_factory=lambda: os.environ.get(
        "ORCH_PERCEPTION_MODE", ""))

    # TTS 参数
    tts_type: str = "mltts"
    tts_speaker_id: str = "17"
    # 流式合成：LLM 文本 delta 一到就喂 TTS，音频一出就播（首声快很多）。
    # 关掉则退回「整条回复一次合成」。用 ORCH_TTS_STREAMING=0 回退。
    tts_streaming: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_TTS_STREAMING", "1") not in ("0", "false", "False", ""))

    # OmniLLM 系统提示词。
    #
    # ⚠️ **实测结论（2026-09，qwen3omni 后端）**：
    #   · 输入很短的音频（1~3s、几乎没信息量）时，模型听不出中文内容，
    #     会**自己发挥**——最坏情况整段跑成英文。
    #   · **加语种约束有效**：同一段 1.2s 音频，加「始终用中文」后
    #     6/6 都是中文（不加时见过全英文）。实测见下。
    #   · ⚠️ **「没信息就别回复」压不住**：即使写明"保持沉默"，6 次里
    #     只有 1 次真的短，其余仍会发挥几十上百字。**提示词越长越绕，
    #     越容易跑偏**（有一次写长了直接退化成 210 字全英文）。
    #     所以这里**刻意写得短**，别再加长篇约束 —— 要真正"不回复"，
    #     得在**触发侧**做（比如 ASR 置信度太低就不触发），而不是靠提示词。
    #   · 语音播报场景下还要**避免 Markdown**（模型爱输出列表/加粗），
    #     所以点明"口语化、不要格式标记"。
    #
    # 可用 `ORCH_OMNI_SYSTEM_PROMPT` 覆盖（改措辞不用动代码）。
    # 客户端也能在 session.start 里传 `system_prompt` 覆盖它（优先级更高）。
    omni_system_prompt: str = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_SYSTEM_PROMPT",
        "你是一个实时视频对话助手。请一边观看用户传来的实时视频画面，"
        "一边倾听并用自然口语即时回复，及时回应画面中出现的内容。"
        "你是由魔珐科技开发的人工智能助手：XmovOmni。"
        "请始终使用中文普通话回复，不要使用英文。"
        "回复要口语化、简短自然，不要用 Markdown 或列表符号。"
    ))
    # 回复触发方式：
    #   "asr"       —— **按 ASR 最终文本触发**（推荐）。OmniLLM 持续以
    #                  force_listen 累积视听上下文（"边听边看"），收到
    #                  ASR 的 2pass-offline 时由我方补触发。回复是"看到
    #                  截止此刻的画面 + 听到整句语音"后生成的。
    #   "turnsense" —— 服务端 VAD+TurnSense 判决（原行为）。
    omni_turn_trigger: str = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_TRIGGER", "asr"))

    #: **Omni 视觉开关**（默认开；`ORCH_OMNI_VISION=0` 关）。
    #:
    #: 关掉后**一个视频帧都不发**给 OmniLLM：`offer_frame` 直接跳过，音频
    #: 照常推（Omni 仍可当纯语音对话方 / 听觉理解方）。前端抓帧、人脸、
    #: 原始转储都走各自的路，**不受影响** —— 这个开关只管"往 Omni 送出什么"。
    #:
    #: 为什么必须单独一个开关：`ORCH_OMNI_DESCRIBE=0` 只停"要描述"这件事，
    #: 帧仍按 1fps 持续推、到达即 prefill 进 KV（见 `listen.metrics` 的
    #: `kv_cache_length`）。纯语音场景下那是白白多出来的上行与算力。
    #:
    #: ⚠️ 与 `ORCH_OMNI_DESCRIBE=1` 互斥：不发帧 ⇒ 帧新鲜度闸
    #: （`omni_desc_stale_s`）会永久压住描述，启动时会告警。
    omni_vision: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_VISION", "1") not in ("0", "false", "False", ""))

    # ---- VLM 描述（两阶段）------------------------------------------------
    #
    # Omni description generation remains opt-in; Agent wire shape is fixed.
    omni_describe: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_DESCRIBE", "0") not in ("0", "false", "False", ""))

    #: 每轮描述的**定时触发间隔**（秒）。两次生成之间至少隔这么久，且**不重叠**
    #: （见 `session._desc_loop`）。
    #:
    #: 2026-10-28 起主路径是**VAD 断句点触发**（`omni_desc_on_turn_boundary`），
    #: 这个值是叠加在其上的定时触发周期。默认 1s。
    #:
    #: 回退到纯定时（不要断句点）：`ORCH_OMNI_DESC_ON_TURN_BOUNDARY=0`。
    omni_delta_interval_s: float = field(default_factory=lambda: float(
        os.environ.get("ORCH_OMNI_DELTA_INTERVAL_S", "1.0")))
    #: **定时触发不受"正在说话"限制**（默认开，`ORCH_OMNI_DELTA_ALWAYS`）。
    #:
    #: 开 ⇒ 断句点各触发一次之外，无论 VAD/ASR 有没有活动，每
    #: `omni_delta_interval_s` 秒再触发一次（2026-11-07 口径：用户一边说话
    #: 一边走动、换姿态时描述也要跟上，不能等他说完）。
    #: 关 ⇒ 回到 2026-10-28 的行为：定时心跳只服务静默，说话期间只有断句点
    #: 那一次。
    #:
    #: ⚠️ 不重叠仍由 `_desc_inflight` 保证；间隔从**上一轮完成**起算，所以
    #: 生成慢于间隔时实际周期是 `interval + 生成耗时`，不会在服务端排队。
    omni_delta_always: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_DELTA_ALWAYS", "1") not in ("0", "false", "False", ""))
    #: **VAD 断句点触发一次增量描述**（默认开）。
    #:
    #: 断句点 = ASR 服务端 VAD 关掉一个语音段。今天唯一的证据是
    #: `2pass-offline` 到达（`asr/client.py:_on_offline` → `_mark_closed()`）；
    #: **不能挂 TurnSense** —— 它是条件触发的，真实语音可能一次都不发
    #: （`asr/client.py:16`）。将来外部下发 VAD 断句事件时，从同一个钩子进。
    #:
    #: ⚠️ 触发的这次 decode **赶不上本句的 `on_answer`**（窗口几十毫秒，
    #: decode 秒级）—— 它的消费者是**下一轮**。这是刻意的：绝不等待。
    omni_desc_on_turn_boundary: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_DESC_ON_TURN_BOUNDARY", "1") not in ("0", "false", "False", ""))
    #: **每轮**描述的 token 上限（0 = 不限）。
    #:
    #: 2026-10-28 起每轮也输出**全量 8 键**（只是值压短），所以要给足：
    #: 精简后约 90~120 字，192 留出余量。键值契约下截断只影响最后一行
    #: （`parse_state` 按行解析），不会污染合并后的快照。
    #:
    #: ⚠️ 键名沿用 `delta` 是为了不破坏已有的 env 配置
    #: （`ORCH_OMNI_DELTA_MAX_NEW_TOKENS`）。
    omni_delta_max_new_tokens: int = field(default_factory=lambda: int(
        os.environ.get("ORCH_OMNI_DELTA_MAX_NEW_TOKENS", "192")))
    #: **帧新鲜度闸**（秒）：距最近一次**真正发出去**的视频帧超过这么久，
    #: **不触发**描述（`0` = 关闸，回到 2026-10-29 之前的行为）。
    #:
    #: 为什么必须闸：没有画面时模型不会说"看不到"，而是按 8 键契约
    #: **编造**一份格式完好的快照（实测：停帧 25s 后触发，编出"中年男性、
    #: 白色墙壁"；SOP 11_1026 / 08_2_1026 的尾巴上各复现一次），然后被当
    #: 视觉轮推给 Agent 覆盖 `scene.visual_background`。
    #:
    #: 5s 的依据：实测停帧 7s 时描述还正确、18s 后开始编 —— KV 里的画面
    #: 被挤出去了；闸取 5s 留足余量。恢复推帧后第一份描述是**正确**的
    #: （直连后端做过 A → 停 25s → B 的对照实验）。
    omni_desc_stale_s: float = field(default_factory=lambda: float(
        os.environ.get("ORCH_OMNI_DESC_STALE_S", "5.0")))
    #: 两段模板都可整体覆盖（改措辞不用动代码，与 `ORCH_OMNI_SYSTEM_PROMPT`
    #: 同款）。空 = 用 `omni/describe.py` 里的默认。
    omni_describe_system_prompt: str = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_DESCRIBE_SYSTEM_PROMPT", ""))
    #: 起点那份（带细节）—— 只发一次，进 Agent 的视觉背景。
    omni_describe_full_instruction: str = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_DESCRIBE_FULL_INSTRUCTION", ""))
    #: 每轮那份（同样 8 键，值压到最短）。键名沿用 `delta` 是为了不破坏
    #: 已有的 env（`ORCH_OMNI_DESCRIBE_DELTA_INSTRUCTION`）。
    omni_describe_delta_instruction: str = field(default_factory=lambda: os.environ.get(
        "ORCH_OMNI_DESCRIBE_DELTA_INSTRUCTION", ""))

    # ---- 带置信度的 E2 状态（state head）----------------------------------
    #
    # 1 = 在每次"该更新视觉状态"的那一拍，**并行**调 state head（旁挂容器
    #     :22520）拿枚举槽位 + 置信度；Qwen3-Omni 的文本描述继续跑，只负责
    #     自由文本槽位。0 = 完全老行为（逐字节一致的 E0 路径）。
    omni_state_head: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_STATE_HEAD", "0").strip().lower() not in ("0", "false", "off", "no", ""))
    #: state head 地址。跨机部署时填宿主机 IP（105 编排 → 106 的 :22520）。
    omni_state_url: str = field(default_factory=lambda: os.environ.get(
        "ORCH_STATE_URL", "http://127.0.0.1:22520"))
    #: 超时即**丢弃本轮 state**、退回纯文本。0.8s 的依据：端到端预算
    #: 500ms 加上网络与排队抖动；再等下去这轮状态已经比画面旧了。
    omni_state_timeout_s: float = field(default_factory=lambda: float(
        os.environ.get("ORCH_STATE_TIMEOUT_S", "0.8")))
    #: 送给 state head 的帧数。2 = 当前帧 + 1 秒前那一帧（motion / duration
    #: 靠对比；只有 1 帧时 state head 自动走 image 分支）。
    omni_state_n_frames: int = field(default_factory=lambda: int(
        os.environ.get("ORCH_STATE_N_FRAMES", "2")))
    #: 发前把帧长边缩到多少（0 = 不缩）。与容器侧 `STATE_MAX_MEDIA_PX` 对应；
    #: 在编排侧缩能省掉一次调度/网络带宽，两边设同一个值最省事。
    omni_state_max_px: int = field(default_factory=lambda: int(
        os.environ.get("ORCH_STATE_MAX_PX", "640")))
    #: 渲染成 ``EMOTION: dissatisfied (0.82)`` 形态。关掉则只给 label。
    omni_state_conf_in_text: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_STATE_CONF_IN_TEXT", "1").strip().lower() not in
        ("0", "false", "off", "no"))
    #: 连续失败多少次熔断（之后 ``omni_state_cooldown_s`` 秒内不再尝试）。
    #: 熔断期间行为 = `omni_state_head=0`，即纯文本 E0。
    omni_state_fail_threshold: int = field(default_factory=lambda: int(
        os.environ.get("ORCH_STATE_FAIL_THRESHOLD", "5")))
    omni_state_cooldown_s: float = field(default_factory=lambda: float(
        os.environ.get("ORCH_STATE_COOLDOWN_S", "30.0")))
    #: E2 **只出这些槽位**（逗号分隔的题集 id）。空 / ``all`` / ``*`` = 问全套。
    #:
    #: 默认**空**：schema 对齐后枚举槽位全部归 state head，文本不再答枚举，
    #: 白名单只会造成"两头都不答"的空洞。
    #: 回滚到 2026-11-19 的白名单形态时显式给
    #: ``ORCH_STATE_SLOTS=attn.gaze,beh.activity,rel.person_count,rel.interaction``
    #: （见 `state_schema.DEFAULT_STATE_SLOTS`）。
    omni_state_slots: str = field(default_factory=lambda: os.environ.get(
        "ORCH_STATE_SLOTS", ""))
    #: Qwen3-Omni 只出**自由文本槽位**（FEATURE / ENV.objects /
    #: POSITION.relative_positions / 一行短描述）。仅在 `omni_state_head=1`
    #: 时生效 —— 没有 state head 的话把枚举槽位也砍掉就什么都剩不下了。
    omni_text_short: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_TEXT_SHORT", "1").strip().lower() not in
        ("0", "false", "off", "no"))
    #: 文本侧**只出两行描述**（``FEATURE`` / ``ENV``），schema
    #: §3 的枚举槽位**全部**交给 state head（``ORCH_TEXT_DESC_ONLY``）。
    #:
    #: 与 `omni_text_short` 的区别：短文本仍是"8 键契约、值压短"，这里干脆
    #: 换 system prompt、只写关键短语。同样要求 `omni_state_head=1`，且
    #: `omni_state_slots` 必须为空（文本不再答枚举，白名单留着会出现
    #: "两头都不答"的空洞 —— session 里会告警并强制按全量处理）。
    omni_text_desc_only: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_TEXT_DESC_ONLY", "1").strip().lower() not in
        ("0", "false", "off", "no", ""))
    #: desc-only 的 token 上限（硬截断）。两行关键词 ≈ 20~30 token，32 留余量；
    #: 截断只可能砍到最后一行 ENV。注意服务端在某些路径上不一定执行这个值
    #: （2026-11-20 实测 16 也没截断），所以提示词本身必须限定字数。
    omni_desc_only_max_new_tokens: int = field(default_factory=lambda: int(
        os.environ.get("ORCH_OMNI_DESC_ONLY_MAX_NEW_TOKENS", "32")))
    #: state head 的**独立定时器**（秒，0 = 关）。开时 state head 不再等
    #: 文本轮结束，按固定节拍自己跑（帧历史本身就是 1Hz，1s 是上限）。
    #:
    #: 关掉（0）⇒ 回到 2026-11-19 的老行为：跟着文本触发、被
    #: `_desc_inflight` 挡，实际周期 = 文本耗时 + interval。
    omni_state_interval_s: float = field(default_factory=lambda: float(
        os.environ.get("ORCH_STATE_INTERVAL_S", "1.0")))
    #: 每拍请求的 stage：``full`` 才含 ``env.scene``（schema §3 的
    #: ``ENV.scene`` 只有这一条路能拿到）；``turn`` 仅作回滚值。
    omni_state_stage: str = field(default_factory=lambda: (
        os.environ.get("ORCH_STATE_STAGE", "full").strip().lower() or "full"))

    # 人脸（阶段 4）—— 实现走 board-face-and-cloud-infer/G1 的官方 g1face 包
    #
    # ⚠️ `face_g1_root` 与 `face_model_dir` 是**两个不同的根**，不能合并：
    #    检测模型（blazeface 等）由 C 侧按 `g1_face_create(model_dir)` 的入参解析，
    #    而身份模型 `models/buffalo_l/` 由 G1IdentifyRuntime 按 g1_root 解析。
    #    不设 g1_root 时自动探测「与本仓库同级的 board-face-and-cloud-infer/G1」。
    face_g1_root: Optional[str] = field(default_factory=lambda: os.environ.get(
        "ORCH_G1_ROOT"))
    face_lib_path: Optional[str] = field(default_factory=lambda: os.environ.get(
        "ORCH_FACE_SO"))
    face_model_dir: Optional[str] = field(default_factory=lambda: os.environ.get(
        "ORCH_FACE_MODELS"))
    face_db_path: Optional[str] = field(default_factory=lambda: os.environ.get(
        "ORCH_FACE_DB"))
    #: 唤醒判据：track 连续在场多少毫秒算唤醒。2000 = C 侧 `wake_ms_high`，
    #: 也 = IC 的 passerby 阈值（低于它 IC 判 passerby、永不 GREET），两边必须同值。
    face_wake_dwell_ms: int = field(default_factory=lambda: int(os.environ.get(
        "ORCH_FACE_WAKE_DWELL_MS", "2000")))
    #: 身份识别总开关。关掉只做检测/唇动/唤醒。
    face_identify: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_FACE_IDENTIFY", "1") not in ("0", "false", "False", ""))
    #: 在线注册：**默认关**。上游默认把不在库的人注册进内存库，
    #: 在编排场景会把每个路人都写成"熟人"。我们另外也永不落盘。
    face_no_enroll: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_FACE_NO_ENROLL", "1") not in ("0", "false", "False", ""))
    #: 识别阈值（LOW/MEDIUM 分界）。0.36 来自上游 100 轮交叉验证。
    face_threshold: float = field(default_factory=lambda: float(os.environ.get(
        "ORCH_FACE_THRESHOLD", "0.36")))

    #: **人脸服务化**：远端 G1 人脸服务基地址（如 http://192.168.89.105:8767）。
    #:
    #: 设了 ⇒ 走 ``RemoteFaceProvider``（HTTP，**不** CDLL、不需要 .so /
    #: OpenCV / 本地模型 / 人脸库）；空 ⇒ 本地 ``G1FaceProvider``（现状）。
    #: 两种模式并存不是过渡 —— 设备端/机器人本地直调延迟更低（省一次网络
    #: 往返 + JPEG 编解码），云端/测试环境才走服务化。
    #:
    #: 105 上的服务见 board-face-and-cloud-infer/G1/服务使用与更新.md。
    face_service_url: str = field(default_factory=lambda: os.environ.get(
        "ORCH_FACE_SERVICE_URL", ""))
    #: 远端单帧 HTTP 往返超时（秒）。超时只丢这一帧 + 重连，
    #: **不阻塞音频路径**（``FaceWorker.offer`` 是 put_nowait）。
    face_service_timeout_s: float = field(default_factory=lambda: float(
        os.environ.get("ORCH_FACE_SERVICE_TIMEOUT_S", "2.0")))
    #: 8PCM 门控（106:8768 的「完整 8PCM」变体）。开 ⇒ 每次 detect 必须带上
    #: 客户端送来的 8 声道 PCM（``audio`` 消息里的 ``pcm8_base64``），并且
    #: **没有新 PCM 的帧不发** —— 8768 缺 PCM 直接回 422，不降级成纯视觉。
    #: 关 ⇒ 完全维持 8767 的旧行为（只发图片帧）。
    #: 打开时必须同时把 ``ORCH_FACE_SERVICE_URL`` 指到 8768。
    face_pcm8: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_FACE_PCM8", "") not in ("", "0", "false", "False"))
    #: 人脸服务的**音频输入模式**（远端 provider 用）：
    #:   ``pcm8`` —— 8768/8769：客户端原始 8 声道裸 PCM；
    #:   ``wav``  —— 8773 CAST-ASD：每帧一片 40ms **AEC 后单声道 WAV**
    #:                （播报回声已被消掉，唇动不会被 TTS 误触发）；
    #:   ``none`` —— 纯视觉（8767）。
    #: 缺省由 ``ORCH_FACE_PCM8`` 推导，向后兼容老脚本。
    face_audio: str = field(default_factory=lambda: (
        os.environ.get("ORCH_FACE_AUDIO", "").strip().lower()
        or ("pcm8" if os.environ.get("ORCH_FACE_PCM8", "") not in
            ("", "0", "false", "False") else "none")))
    #: wav 模式下 AEC 断流时的回退：``silence`` = 补静音保持 25Hz 契约
    #: （``speaking=false``，人脸/身份仍工作）；``none`` = 停止发帧。
    face_audio_fallback: str = field(default_factory=lambda: os.environ.get(
        "ORCH_FACE_AUDIO_FALLBACK", "silence").strip().lower())
    #: **唇动切分**：用 8773 的多模态「主说话人是否在说话」结论，在用户
    #: 停下时给 ASR 发一次 ``is_speaking=false``，把当前 VAD 段提前收尾。
    #: 纯 VAD 只管能量停顿：说完一句、背景有人马上接话时会把两句合成一段。
    #:   ``off``    = 关闭（默认，行为与纯 VAD 逐字节一致）；
    #:   ``shadow`` = 只记「本应切在何时」的日志，不发给 ASR（灰度观察）；
    #:   ``apply``  = 真的切，后续音频走下一段识别。
    #: 规则与三场录制的实测见 ``orchestrator/asr/lip_cut.py``。
    lip_cut: str = field(default_factory=lambda: os.environ.get(
        "ORCH_LIP_CUT", "off").strip().lower())
    #: 武装条件：本 ASR 段内主说话人需持续说话多久才允许切（防背景人声）。
    lip_cut_arm_ms: int = field(default_factory=lambda: int(os.environ.get(
        "ORCH_LIP_CUT_ARM_MS", "240")))
    #: 触发条件：武装后主说话人连续多久没说话就切。8773 自己已有
    #: hold_frames=3（≈120ms）平滑，这里默认只加一帧去抖 —— 不能再叠长
    #: 确认窗，否则会切进下一句（实测 f712：7.9s 干净、8.0s 切进笑声）。
    lip_cut_silence_ms: int = field(default_factory=lambda: int(os.environ.get(
        "ORCH_LIP_CUT_SILENCE_MS", "40")))
    #: 切一次之后的冷却（毫秒），冷却期内不重复触发。
    lip_cut_cooldown_ms: int = field(default_factory=lambda: int(os.environ.get(
        "ORCH_LIP_CUT_COOLDOWN_MS", "800")))
    #: 录制时是否向客户端要 8 声道原始 PCM（存成 ``-raw8.flac``）。
    #:
    #: 与 ``face_pcm8`` 解耦：人脸要不要 PCM 是**算法**需求，转储要不要是
    #: **数据**需求。两者任一为真，客户端就会在 ``session.ready`` 里看到
    #: ``want_pcm8=true`` 并开始随音频块带 ``pcm8_base64``（8ch@16k 的
    #: base64 ≈ 341KB/s，只在录制期间有）。
    #:
    #: 关 ⇒ 录制的原始输入音频退回单声道 mic（客户端送什么就存什么）。
    dump_pcm8: bool = field(default_factory=lambda: os.environ.get(
        "ORCH_DUMP_PCM8", "1") not in ("0", "false", "False"))

    # 调参
    tick_interval_s: float = 0.05
    playback_delay_ms: int = 200
    # 会话收尾超时：等 ASR 最终结果 + 各组件 flush 的总上限。
    # 实测 ASR 从 is_speaking=false 到 is_final 约 1~2s，留足余量。
    drain_timeout_s: float = 20.0

    @classmethod
    def from_env(cls) -> "Settings":
        # Load the repository config regardless of cwd; shell/script values win.
        load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
        s = cls()
        if os.environ.get("ORCH_DOWNSTREAM_MODE"):
            s.downstream_mode = os.environ["ORCH_DOWNSTREAM_MODE"]
        if os.environ.get("ORCH_ENABLE_FACE"):
            s.enable_face = os.environ["ORCH_ENABLE_FACE"] not in ("0", "false", "")
        return s


def normalize_perception_mode(value: object) -> Optional[str]:
    """把外部写法归一成三种模式之一；不认识返回 ``None``。

    别名归一只有一处（``PerceptionMode.try_parse``）。枚举按需导入，
    模块加载阶段不碰 InteractionCore。
    """
    if value is None:
        return None
    from orchestrator.perception import PerceptionMode
    parsed = PerceptionMode.try_parse(value)
    return parsed.value if parsed is not None else None


def perception_mode_from_hello(hello: Optional[dict]) -> Optional[str]:
    """从 session.start 里取终端声明的模式。

    支持 ``hello["perception_mode"]``，也支持 ``caps`` 里的
    ``"perception_mode:<value>"`` 字符串或 ``{"perception_mode": ...}``。
    """
    if not hello:
        return None
    declared = normalize_perception_mode(hello.get("perception_mode"))
    if declared:
        return declared
    for item in hello.get("caps") or []:
        if isinstance(item, str) and item.startswith("perception_mode:"):
            declared = normalize_perception_mode(item.split(":", 1)[1])
            if declared:
                return declared
        elif isinstance(item, dict):
            declared = normalize_perception_mode(item.get("perception_mode"))
            if declared:
                return declared
    return None


def resolve_perception_mode(configured: object,
                            hello: Optional[dict]) -> tuple[str, str]:
    """返回 ``(mode, source)``；环境变量覆盖客户端声明。"""
    env = normalize_perception_mode(configured)
    declared = perception_mode_from_hello(hello)
    if env and declared and env != declared:
        return env, "env-overrides-caps"
    if env:
        return env, "env"
    if declared:
        return declared, "caps"
    return "full", "default"
