"""感知模式对采集端的门控。

模式是唯一依据：环境变量只提供默认值和部署侧能力，冲突时以模式为准，
并把冲突说给操作者听。这里只放纯函数，方便单测。
"""
from __future__ import annotations

#: 需要人脸的模式。纯语音不初始化人脸、不跑人脸 worker。
FACE_MODES = ("full", "face_voice")
#: 需要视觉的模式。人脸+语音只用人脸，不跑 Omni / VLM。
VISION_MODES = ("full",)


def uses_face(mode: str) -> bool:
    return mode in FACE_MODES


def uses_vision(mode: str) -> bool:
    return mode in VISION_MODES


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
