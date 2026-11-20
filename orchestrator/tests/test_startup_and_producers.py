"""启动期硬依赖与采集端模式门控。"""

import urllib.error

import pytest

from orchestrator.perception import (
    describe_enabled,
    producer_conflicts,
    uses_face,
    uses_vision,
    wants_video_message,
)
from orchestrator.startup import (
    StartupError,
    check_decision_service,
    decision_probe_disabled,
    require_decision_probe,
)


def test_probe_disable_is_a_startup_error():
    for value in ("0", "false", "OFF", "no"):
        env = {"ORCH_IC_DECISION_PROBE": value}
        assert decision_probe_disabled(env) is True
        with pytest.raises(StartupError):
            require_decision_probe(env)


def test_probe_must_be_explicitly_left_on():
    assert decision_probe_disabled({}) is False
    assert decision_probe_disabled({"ORCH_IC_DECISION_PROBE": "1"}) is False
    assert decision_probe_disabled({"ORCH_IC_DECISION_PROBE": ""}) is False
    require_decision_probe({})
    require_decision_probe({"ORCH_IC_DECISION_PROBE": "1"})


def test_unreachable_decision_service_fails_startup():
    def boom(url, timeout=0):
        raise urllib.error.URLError("connection refused")

    with pytest.raises(StartupError):
        check_decision_service("http://127.0.0.1:9", opener=boom)


def test_5xx_from_decision_service_fails_startup():
    def broken(url, timeout=0):
        raise urllib.error.HTTPError(url, 503, "boom", {}, None)

    with pytest.raises(StartupError):
        check_decision_service("http://lux", opener=broken)


def test_4xx_still_means_the_service_is_up():
    def not_found(url, timeout=0):
        raise urllib.error.HTTPError(url, 404, "nope", {}, None)

    check_decision_service("http://lux", opener=not_found)


def test_reachable_decision_service_passes():
    calls: list[str] = []

    def ok(url, timeout=0):
        calls.append(url)
        return object()

    check_decision_service("http://lux", opener=ok)
    assert calls == ["http://lux"]


def test_mode_decides_producers():
    assert uses_face("full") and uses_face("face_voice")
    assert not uses_face("voice_only")
    assert uses_vision("full")
    assert not uses_vision("face_voice")
    assert not uses_vision("voice_only")
    assert wants_video_message("voice_only", "video_face") is False
    assert wants_video_message("face_voice", "video_face") is True
    assert wants_video_message("face_voice", "video_omni") is False
    assert wants_video_message("full", "video_omni") is True


def test_description_is_gated_by_vision_mode():
    """face_voice / voice_only 即使环境开关开着也不跑 Omni 描述。"""
    assert describe_enabled("full", True) is True
    assert describe_enabled("face_voice", True) is False
    assert describe_enabled("voice_only", True) is False
    assert describe_enabled("full", False) is False


def test_env_producers_conflicting_with_the_mode_are_reported():
    conflicts = producer_conflicts(
        "voice_only", enable_face=True, omni_vision=True, omni_describe=True)
    assert len(conflicts) == 2
    assert all("以模式为准" in c for c in conflicts)

    face = producer_conflicts(
        "face_voice", enable_face=True, omni_vision=True, omni_describe=False)
    assert len(face) == 1
    assert "ORCH_OMNI_VISION" in face[0]

    assert producer_conflicts(
        "full", enable_face=True, omni_vision=True, omni_describe=True) == []
