"""把 ``vendor/interactioncore`` 以源码目录方式放进 ``sys.path``。

InteractionCore 不要求 ``pip install -e``。这段引导只做路径，不导入任何
``interaction`` 模块 —— 否则每个 import 配置的脚本都会连带拉起整个 IC
运行时（policy / runtime / numpy…），配置模块就不再是叶子了。

⚠️ 环境里若还装着旧的 editable ``interaction``，它的 ``__editable__``
finder 位于 ``sys.meta_path``，**先于** ``sys.path`` 生效 —— 这里插路径也
盖不过，必须先 ``pip uninstall interaction``。run_orch_*.sh 已在启动时检查。
"""
from __future__ import annotations

import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "interactioncore"


def ensure_vendor_on_path() -> None:
    if VENDOR.is_dir() and str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
