import json
import subprocess
import sys
from pathlib import Path

from orchestrator.config import (
    Settings,
    normalize_perception_mode,
    perception_mode_from_hello,
    resolve_perception_mode,
)
from orchestrator.interaction.inprocess import InProcessICClient
from orchestrator.perception import PERCEPTION_MODES
from orchestrator.protocol import SessionReady, to_json


def test_every_declared_mode_works_end_to_end():
    """清单里的每个模式都能被 hello 声明并归一 —— 不是自我复述定义式。"""
    for mode in PERCEPTION_MODES:
        assert normalize_perception_mode(mode) == mode
        assert resolve_perception_mode(
            "", {"caps": [f"perception_mode:{mode}"]}
        ) == (mode, "caps")


def test_config_import_does_not_pull_the_ic_runtime():
    """配置是叶子模块：import 它不应连带加载 policy / runtime。"""
    root = Path(__file__).resolve().parents[2]
    code = ("import sys, orchestrator.config; "
            "print(','.join(sorted(m for m in sys.modules "
            "if m.startswith('interaction'))))")
    out = subprocess.run([sys.executable, "-c", code], cwd=root,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ""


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
