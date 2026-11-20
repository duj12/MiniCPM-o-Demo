"""编排侧的外部请求欢迎：模式闸 + 转给 IC 的请求。"""

# 先导入本包：``orchestrator.interaction.__init__`` 会把 vendor 源码目录
# 放进 sys.path，之后的 ``interaction.*`` 才能解析（单跑本文件也成立）。
from orchestrator.interaction.inprocess import (
    GREET_MODES,
    InProcessICClient,
    greet_supported,
)

from interaction.rules import EXTERNAL_GREET, RULE_MODES


class FakeEngine:
    def __init__(self, status: str = "accepted") -> None:
        self.status = status
        self.calls: list[dict] = []

    def request_greet(self, *, display_name=None, identity_id=None, reason=None):
        self.calls.append({"display_name": display_name,
                           "identity_id": identity_id,
                           "reason": reason})
        return self.status


def _client(mode: str, engine=None) -> InProcessICClient:
    client = InProcessICClient("s1", perception_mode=mode)
    client.available = True
    client._engine = engine
    return client


def test_greet_modes_track_the_rule_table():
    """外呼欢迎的模式集合来自规则表，不另存一份字面量。"""
    assert set(GREET_MODES) == {mode.value for mode in RULE_MODES[EXTERNAL_GREET]}


def test_only_voice_only_supports_external_greet():
    assert greet_supported("voice_only") is True
    assert greet_supported("full") is False
    assert greet_supported("face_voice") is False


def test_other_modes_are_rejected_before_reaching_ic():
    engine = FakeEngine()
    assert _client("full", engine).request_greet(display_name="小王") == "ignored"
    assert _client("face_voice", engine).request_greet() == "ignored"
    assert engine.calls == []


def test_voice_only_forwards_the_request():
    engine = FakeEngine("deferred")
    client = _client("voice_only", engine)

    status = client.request_greet(display_name="小王", identity_id="u1",
                                  reason="visitor")

    assert status == "deferred"
    assert engine.calls == [{"display_name": "小王", "identity_id": "u1",
                             "reason": "visitor"}]


def test_unavailable_or_old_ic_is_not_accepted():
    assert _client("voice_only", None).request_greet() == "ignored"
    assert _client("voice_only", object()).request_greet() == "ignored"
