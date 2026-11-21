"""Host integration of local InteractionCore and the independent Agent service."""
from orchestrator._vendor import ensure_vendor_on_path

# InteractionCore 以**源码目录**方式引用（`vendor/interactioncore`），
# 不要求 `pip install -e ./vendor/interactioncore`。引导细节见
# `orchestrator._vendor`。
ensure_vendor_on_path()

from .agent import AgentClient  # noqa: E402
from .inprocess import InProcessICClient  # noqa: E402
from .downstream import InteractionDownstream  # noqa: E402

__all__ = ["AgentClient", "InProcessICClient", "InteractionDownstream"]
