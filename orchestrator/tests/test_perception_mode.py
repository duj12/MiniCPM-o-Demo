import json

from orchestrator.config import (
    PERCEPTION_MODES,
    PerceptionMode,
    Settings,
    normalize_perception_mode,
    perception_mode_from_hello,
    resolve_perception_mode,
)
from orchestrator.interaction.inprocess import InProcessICClient
from orchestrator.protocol import SessionReady, to_json


def test_mode_list_derives_from_the_enum():
    """新增模式只改枚举：编排侧的清单跟着走。"""
    assert PERCEPTION_MODES == tuple(mode.value for mode in PerceptionMode)


def test_normalize_accepts_aliases_and_rejects_unknown():
    assert normalize_perception_mode("full") == "full"
    assert normalize_perception_mode("face-voice") == "face_voice"
    assert normalize_perception_mode("voice") == "voice_only"
    assert normalize_perception_mode("nonsense") is None
    assert normalize_perception_mode(None) is None


def test_declared_in_hello_field_and_caps():
    assert perception_mode_from_hello(
        {"perception_mode": "voice_only"}) == "voice_only"
    assert perception_mode_from_hello(
        {"caps": ["playback_anchor", "perception_mode:face_voice"]}
    ) == "face_voice"
    assert perception_mode_from_hello(
        {"caps": [{"perception_mode": "voice_only"}]}) == "voice_only"
    assert perception_mode_from_hello({}) is None


def test_resolve_defaults_to_full():
    assert resolve_perception_mode("full", None) == ("full", "env")
    assert resolve_perception_mode("junk", {}) == ("full", "default")
    assert resolve_perception_mode(None, {"perception_mode": "voice_only"}) == (
        "voice_only", "caps")


def test_unset_env_leaves_the_declaration_in_charge(monkeypatch):
    """未设 ORCH_PERCEPTION_MODE 时不能拿默认值冒充「运维覆盖」。"""
    monkeypatch.delenv("ORCH_PERCEPTION_MODE", raising=False)
    cfg = Settings()
    assert cfg.perception_mode == ""
    assert resolve_perception_mode(
        cfg.perception_mode, {"perception_mode": "voice_only"}
    ) == ("voice_only", "caps")


def test_env_overrides_declaration():
    assert resolve_perception_mode(
        "face_voice", {"perception_mode": "voice_only"}
    ) == ("face_voice", "env-overrides-caps")
    assert resolve_perception_mode(
        "face_voice", {"perception_mode": "face_voice"}
    ) == ("face_voice", "env")


def test_session_ready_carries_mode():
    payload = json.loads(to_json(SessionReady(session_id="s1",
                                              perception_mode="voice_only")))
    assert payload["perception_mode"] == "voice_only"


def test_client_remembers_mode():
    client = InProcessICClient("s1", perception_mode="face_voice")
    assert client.perception_mode == "face_voice"
