"""回放工具与用例清单的感知模式支持。"""

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test_data" / "tdd"))

import orchestrator_replay  # noqa: E402
import run_suite  # noqa: E402


def _args(argv):
    return orchestrator_replay.build_parser().parse_args(argv)


def test_replay_accepts_every_declared_mode():
    from orchestrator.perception import PERCEPTION_MODES
    for mode in PERCEPTION_MODES:
        assert _args(["--audio", "x.wav", "--perception-mode",
                      mode]).perception_mode == mode


def test_mode_argument_defaults_to_full():
    assert _args(["--audio", "x.wav"]).perception_mode == "full"


def test_mode_argument_accepts_the_three_modes():
    for mode in ("full", "face_voice", "voice_only"):
        assert _args(["--audio", "x.wav", "--perception-mode", mode]).perception_mode == mode


def test_unknown_mode_is_rejected():
    with pytest.raises(SystemExit):
        _args(["--audio", "x.wav", "--perception-mode", "everything"])


def test_hello_declares_the_mode():
    assert orchestrator_replay.hello_caps("full") == [
        "playback_anchor", "perception_mode:full"]
    assert orchestrator_replay.hello_caps("voice_only") == [
        "playback_anchor", "perception_mode:voice_only"]


def test_inputs_are_suppressed_by_mode():
    assert orchestrator_replay.frame_plan("full") == (True, True)
    assert orchestrator_replay.frame_plan("face_voice") == (True, False)
    assert orchestrator_replay.frame_plan("voice_only") == (False, False)


def test_only_voice_only_cases_request_an_external_greet():
    case = {"id": "x", "greet": {"display_name": "小王"}}
    assert run_suite.greet_enabled(case, "voice_only") is True
    assert run_suite.greet_enabled(case, "full") is False
    assert run_suite.greet_enabled(case, "face_voice") is False
    assert run_suite.greet_enabled({"id": "x"}, "voice_only") is False


def test_cases_default_to_full():
    assert run_suite.case_modes({"id": "a"}) == ["full"]
    assert run_suite.case_modes({"id": "a", "modes": []}) == ["full"]


def test_cases_expand_to_their_declared_modes():
    assert run_suite.case_modes(
        {"id": "a", "modes": ["face_voice", "voice_only"]}
    ) == ["face_voice", "voice_only"]


def test_unknown_case_mode_is_rejected():
    with pytest.raises(ValueError):
        run_suite.case_modes({"id": "a", "modes": ["full", "audio_only"]})


def test_runs_expand_per_case_and_mode():
    clips = [
        {"id": "a", "suite": "v2"},
        {"id": "b", "suite": "v2", "modes": ["full", "voice_only"]},
    ]
    runs = run_suite.expand_runs(clips)
    assert [(c["id"], m) for c, m in runs] == [
        ("a", "full"),
        ("b", "full"),
        ("b", "voice_only"),
    ]


def test_playback_reports_after_disconnect_are_dropped():
    """服务端 drain 完会先断：收尾里再回报播放状态不能把回放判成失败。"""
    class ClosedSocket:
        async def send(self, _payload):
            raise RuntimeError("no close frame received or sent")

    client = orchestrator_replay.OrchestratorReplayClient(
        "ws://127.0.0.1:1", orchestrator_replay.VirtualClock())
    client.closed = True
    client.ws = ClosedSocket()
    asyncio.run(client.send_playback("r1", "stopped"))


def test_run_ids_stay_unique_across_modes():
    case = {"id": "v2-01-1"}
    assert run_suite.run_id(case, "full") == "v2-01-1"
    assert run_suite.run_id(case, "voice_only") == "v2-01-1__voice_only"
