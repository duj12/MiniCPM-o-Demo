#!/usr/bin/env python3
"""Replay every status=runnable clip and score its observations.

Blocked clips stay out of the run. agent_gate does not fail a clip.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "test_data" / "tdd" / "cases.json"
PY = "/root/miniconda3/envs/orch105/bin/python"
#: Shadow orchestrators run on another port (run_orch_105.sh ORCH_PORT).
PORT = os.environ.get("ORCH_REPLAY_PORT", "8100")
OUT = Path(os.environ.get("ORCH_TDD_OUT", "/tmp/sop_tdd_v2"))

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test_data" / "tdd"))
from orchestrator.perception import PERCEPTION_MODES  # noqa: E402
from score import blocked_cases, load_cases, runnable_cases, score_paths  # noqa: E402


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with (OUT / "progress.txt").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


#: 感知模式。缺省完整版 —— 老用例不用改。取值从同一份定义派生。
MODES = tuple(PERCEPTION_MODES)
DEFAULT_MODE = "full"


def case_modes(case: dict) -> list[str]:
    """这条用例适用的模式（缺省 full）。矩阵只决定覆盖范围，不做反向断言。"""
    declared = case.get("modes") or [DEFAULT_MODE]
    modes = [str(m) for m in declared]
    bad = [m for m in modes if m not in MODES]
    if bad:
        raise ValueError(f"case {case.get('id')} has unknown modes {bad}")
    return modes


def expand_runs(clips: list[dict]) -> list[tuple[dict, str]]:
    """按声明展开成 (用例, 模式)；同一段素材不同模式各跑一遍。"""
    return [(clip, mode) for clip in clips for mode in case_modes(clip)]


def run_id(case: dict, mode: str) -> str:
    """产物名。完整版沿用原 id，别的模式加后缀，避免互相覆盖。"""
    cid = case["id"]
    return cid if mode == DEFAULT_MODE else f"{cid}__{mode}"


#: 外部请求欢迎走编排服务的 HTTP 接口；本地/影子服务是明文。
GREET_SCHEME = os.environ.get("ORCH_REPLAY_HTTP_SCHEME", "http")


def greet_enabled(case: dict, mode: str) -> bool:
    """这条用例要不要在回放期间请求一次外部欢迎。

    只有纯语音需要：完整版/人脸+语音会自动欢迎，接口对它们返回 409。
    用例用 ``"greet": {"display_name": ...}`` 声明；没有就不请求。
    """
    return mode == "voice_only" and bool(case.get("greet"))


def _active_sessions() -> int | None:
    """服务端当前登记的会话数；拿不到返回 None。"""
    url = f"{GREET_SCHEME}://127.0.0.1:{PORT}/healthz"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            return int(json.loads(resp.read().decode()).get("active_sessions", 0))
    except Exception:  # noqa: BLE001
        return None


def _greet_poller(case: dict, stop: threading.Event) -> None:
    """本场成为唯一活跃会话后再请求欢迎；accepted 之后停，忙时由 IC 排队。

    为什么要等「唯一」：接口不带 session_id 时走唯一活跃会话兜底，而上一场
    收尾的会话可能还没摘掉 —— 抢在那一刻请求，欢迎会投给上一场，本场落空。
    """
    body = json.dumps(case.get("greet") or {}, ensure_ascii=False).encode()
    url = f"{GREET_SCHEME}://127.0.0.1:{PORT}/v1/ic/greet"
    deadline = time.monotonic() + 30
    while not stop.is_set() and time.monotonic() < deadline:
        if _active_sessions() != 1:
            time.sleep(0.3)
            continue
        try:
            req = urllib.request.Request(
                url, data=body, method="POST",
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=2) as resp:
                status = json.loads(resp.read().decode() or "{}").get("status")
            if status == "accepted":
                return
        except Exception:  # noqa: BLE001 —— 会话还没就绪 / 暂时不可达，继续等
            pass
        time.sleep(0.5)


def replay(clip: dict, mode: str = DEFAULT_MODE) -> tuple[Path, Path, int]:
    rid = run_id(clip, mode)
    events = OUT / f"{rid}.events.jsonl"
    rlog = OUT / f"{rid}.replay.log"
    video = ROOT / "test_data" / clip["video"]
    cmd = [
        PY, "-u", str(ROOT / "orchestrator_replay.py"),
        "--video", str(video),
        "--host", "127.0.0.1", "--port", PORT,
        "--ic-events-out", str(events),
        "--no-show", "--mute",
        "--face-size", "1280x720",
        "--perception-mode", mode,
        "--drain-s", "40",
        "--wait-reply-s", "20",
    ]
    # 本地/影子编排服务可能只跑明文 HTTP；默认 wss 会变成
    # "SSL: WRONG_VERSION_NUMBER"。设 ORCH_REPLAY_WS=1 走 ws://。
    if os.environ.get("ORCH_REPLAY_WS", "").strip().lower() in ("1", "true", "yes", "on"):
        cmd.append("--ws")
    stop = threading.Event()
    greeter = None
    if greet_enabled(clip, mode):
        greeter = threading.Thread(
            target=_greet_poller, args=(clip, stop), daemon=True)
        greeter.start()
    t0 = time.monotonic()
    try:
        with rlog.open("w", encoding="utf-8") as fo:
            proc = subprocess.run(
                cmd, cwd=str(ROOT), stdout=fo, stderr=subprocess.STDOUT, timeout=700,
            )
        code = proc.returncode
    except subprocess.TimeoutExpired:
        code = 124
    finally:
        stop.set()
    log(
        f"REPLAY {rid} exit={code} wall={time.monotonic() - t0:.0f}s "
        f"bytes={events.stat().st_size if events.is_file() else 0}"
    )
    return events, rlog, code


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = load_cases(CASES)
    wanted = set(sys.argv[1:])
    clips = runnable_cases(cases)
    if wanted:
        clips = [c for c in clips if c["id"] in wanted or c["suite"] in wanted
                 or any(w.startswith(c["id"] + "__") for w in wanted)]
    blocked = blocked_cases(cases)
    (OUT / "blocked.json").write_text(
        json.dumps(
            [
                {"id": c["id"], "suite": c["suite"], "blocked_reason": c.get("blocked_reason")}
                for c in blocked
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    runs = expand_runs(clips)
    # `x__voice_only` 这种写法只跑那一种模式，不跟着把同一条的其他模式也跑掉。
    specific = {w for w in wanted if "__" in w}
    if specific:
        runs = [(c, m) for (c, m) in runs if run_id(c, m) in specific]
    if not runs:
        log("no runnable clips")
        return 2
    summary = OUT / "summary.jsonl"
    if not wanted:
        summary.write_text("", encoding="utf-8")
        (OUT / "progress.txt").write_text("", encoding="utf-8")
    log(f"START runnable={len(clips)} runs={len(runs)} blocked={len(blocked)}")
    fails = 0
    counts: dict[str, dict[str, int]] = {}
    for i, (clip, mode) in enumerate(runs, 1):
        video = ROOT / "test_data" / (clip.get("video") or "")
        rid = run_id(clip, mode)
        log(f"RUN {i}/{len(runs)} {rid}")
        if not video.is_file():
            report = {
                "id": rid,
                "suite": clip["suite"],
                "mode": mode,
                "verdict": "INCONCLUSIVE",
                "observations": [],
                "reason": f"missing video {video}",
            }
        else:
            events, rlog, code = replay(clip, mode)
            report = score_paths(clip, events, rlog)
            report["id"] = rid
            report["mode"] = mode
            report["replay_exit"] = code
        obs_path = OUT / f"{rid}.observation.json"
        obs_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["observation_json"] = str(obs_path)
        verdict = report["verdict"]
        bucket = counts.setdefault(clip["suite"], {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0})
        bucket[verdict] = bucket.get(verdict, 0) + 1
        if verdict != "PASS":
            fails += 1
        failed_obs = [o for o in report.get("observations") or [] if not o.get("ok")]
        log(f"SCORE {rid} {verdict} failed={failed_obs}")
        with summary.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(report, ensure_ascii=False) + "\n")
    rollup = {
        "runnable": {suite: sum(v.values()) for suite, v in counts.items()},
        "verdicts": counts,
        "fails": fails,
        "blocked": [
            {"id": c["id"], "suite": c["suite"], "blocked_reason": c.get("blocked_reason")}
            for c in blocked
        ],
    }
    (OUT / "rollup.json").write_text(
        json.dumps(rollup, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"DONE fails={fails} rollup={rollup['verdicts']}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
