"""感知模式对采集端的门控。

模式是唯一依据：环境变量只提供默认值和部署侧能力，冲突时以模式为准，
并把冲突说给操作者听。这里只放纯函数，方便单测。
"""
from __future__ import annotations

# 模式定义只有枚举这一处；能力集合从 has_face / has_vision 派生，
# 新增模式时不用再同步几个字面量元组。
#
# 直接从来源导入（不经过 orchestrator.config）：配置模块要保持轻量，
# 这里才是有 IC 运行时依赖的一层。
from orchestrator._vendor import ensure_vendor_on_path

ensure_vendor_on_path()

from interaction.perception import PerceptionMode  # noqa: E402

#: 三种模式的字符串值 —— 唯一清单在这里，config / 回放 / 用例展开都来取。
PERCEPTION_MODES = tuple(mode.value for mode in PerceptionMode)

#: 需要人脸的模式。纯语音不初始化人脸、不跑人脸 worker。
FACE_MODES = tuple(mode.value for mode in PerceptionMode if mode.has_face)
#: 需要视觉的模式。人脸+语音只用人脸，不跑 Omni / VLM。
VISION_MODES = tuple(mode.value for mode in PerceptionMode if mode.has_vision)


def uses_face(mode: str) -> bool:
    # 不认识的字符串一律 False：模式是静态声明，猜错比不启用更危险。
    return mode in FACE_MODES


def uses_vision(mode: str) -> bool:
    return mode in VISION_MODES


def describe_enabled(mode: str, configured: bool) -> bool:
    """Omni 描述是否真的跑：环境开关与「本模式有视觉」取与。

    face_voice / voice_only 不跑 Omni 视觉，描述自然也不能开 —— 否则
    GREET 会派全量描述、滚动循环也会空转（帧被模式挡掉）。
    """
    return bool(configured) and uses_vision(mode)


def wants_video_message(mode: str, msg_type: str) -> bool:
    """这条视频消息在这个模式下还有没有意义。没意义就别解码。"""
    if msg_type == "video_face":
        return uses_face(mode)
    if msg_type == "video_omni":
        return uses_vision(mode)
    return True


def producer_conflicts(
    mode: str,
    *,
    enable_face: bool,
    omni_vision: bool,
    omni_describe: bool,
) -> list[str]:
    """环境变量要开、但模式里没有的采集端。返回要告警的说明。"""
    conflicts: list[str] = []
    if enable_face and not uses_face(mode):
        conflicts.append(
            f"ORCH_ENABLE_FACE=1 但感知模式是 {mode}（没有人脸）"
            "—— 以模式为准，不初始化人脸"
        )
    if (omni_vision or omni_describe) and not uses_vision(mode):
        conflicts.append(
            f"ORCH_OMNI_VISION/ORCH_OMNI_DESCRIBE 开着但感知模式是 {mode}"
            "（没有视觉）—— 以模式为准，不跑 Omni 视觉/描述"
        )
    return conflicts
