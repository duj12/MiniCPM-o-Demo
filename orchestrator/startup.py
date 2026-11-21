"""启动期硬依赖检查。

三种感知模式都要求 StartLux 可用 —— 没有它就没有
``expects_reply`` / ``is_closing`` / ``barge_class``，IC 只能靠猜或者干脆
不动。以前「关掉探针继续跑」是个静默开关，现象是「能识别、不回复」；
现在它是启动期错误。
"""
from __future__ import annotations

import os
import urllib.error
import urllib.request
from typing import Callable, Mapping

#: 「显式关闭探针」的写法。任何一个都直接拒绝启动。
#: 空字符串等同未设置（与 ``InProcessICClient.connect`` 的读法一致）。
_DISABLED_VALUES = ("0", "false", "off", "no")

def _default_decision_base_url() -> str:
    """与 IC 的 DecisionClient 用同一个默认值，别在这里另抄一份。

    只有这一份默认值：导入失败就让错误暴露，不再悄悄退回另一个硬编码
    地址（那会让两台服务指向不同地方而无人察觉）。
    """
    from orchestrator._vendor import ensure_vendor_on_path
    ensure_vendor_on_path()
    from interaction.decision_client import DEFAULT_BASE_URL
    return DEFAULT_BASE_URL


class StartupError(RuntimeError):
    """启动条件不满足。调用方应记录并退出，不要继续跑。"""


def decision_probe_disabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get("ORCH_IC_DECISION_PROBE", "1").strip().lower() in _DISABLED_VALUES


def require_decision_probe(environ: Mapping[str, str] | None = None) -> None:
    if decision_probe_disabled(environ):
        raise StartupError(
            "ORCH_IC_DECISION_PROBE 被设为关闭 —— 三种感知模式都依赖 StartLux "
            "探针（expects_reply / is_closing / barge_class）。请删除这个环境"
            "变量或设为 1。"
        )


def decision_base_url(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    return (env.get("DECISION_BASE_URL") or _default_decision_base_url()).rstrip("/")


def check_decision_service(
    base_url: str | None = None,
    *,
    opener: Callable[..., object] | None = None,
    timeout: float = 3.0,
) -> None:
    """探一次 StartLux。连不上或 5xx 都算启动失败。

    HTTP 4xx 也算「服务在」：根路径没挂业务接口很正常，能回 404 说明
    进程活着、端口通。
    """
    url = base_url or decision_base_url()
    open_fn = opener or urllib.request.urlopen
    try:
        open_fn(url, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code >= 500:
            raise StartupError(
                f"StartLux（{url}）返回 {exc.code} —— 判断服务不可用，"
                "三种感知模式都无法工作"
            ) from exc
        return
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise StartupError(
            f"连不上 StartLux（{url}）：{exc} —— 判断服务是三种感知模式的"
            "硬依赖，请先启动它，或设 DECISION_BASE_URL 指向正确地址"
        ) from exc


def run_startup_checks(environ: Mapping[str, str] | None = None, *,
                       ask_service: bool = True,
                       **kwargs) -> None:
    require_decision_probe(environ)
    if ask_service:
        check_decision_service(decision_base_url(environ), **kwargs)
