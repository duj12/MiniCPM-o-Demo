#!/usr/bin/env python3
"""收尾产物保留策略回归：8ch flac + AEC mono 默认留下，其余中间件删。

背景（2026-11-27）：排查"ASR 到底听到了什么"时，只有 mkv 里混着的 8ch
不够用 —— 需要单独一条 AEC 之后的单声道。于是默认改为：

  · 保留 ``-raw8.flac``（8 声道原始输入，单独成文件方便抽通道/量电平）
  · 保留 ``-aec.wav``（AEC 输出 = ASR/Omni 的输入）
  · 仍删 ``-mic.wav`` / ``-raw.tsv`` / ``-raw.mjpeg``（8ch 的 ch2-5 能还原 mic）

关掉开关时退回旧行为（只留 ``-raw.mkv``）。这里两个场景都断言。

    python -m orchestrator.tests.test_mux_keep
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from orchestrator import raw_dump as rp  # noqa: E402

SR = 16000
TICK_MS = 40
N_FRAMES = 25
FLAC_FRAMES = SR            # 1s 音频

_failures: list = []


def check(cond: bool, msg: str) -> None:
    print(f"  [{'OK' if cond else 'FAIL'}] {msg}")
    if not cond:
        _failures.append(msg)


def _run(cmd: list) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def _write_wav(path: Path, amp: float) -> None:
    x = (np.sin(np.arange(SR) * 0.05) * amp * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.tobytes())


def _make_session(root: Path, sid: str) -> str:
    """造一场最小录制！mjpeg + tsv + raw8.flac + mic/aec.wav。"""
    one = root / "one.jpg"
    _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
          "-i", "color=c=red:s=64x64", "-frames:v", "1", str(one)])
    jpeg = one.read_bytes()
    one.unlink()

    prefix = str(root / "dump")
    mjpeg = Path(f"{prefix}-{sid}-raw.mjpeg")
    tsv = Path(f"{prefix}-{sid}-raw.tsv")
    with open(mjpeg, "wb") as f:
        for _ in range(N_FRAMES):
            f.write(jpeg)
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("frame_index\tt_ms\tbytes\n")
        for i in range(N_FRAMES):
            f.write(f"{i}\t{i * TICK_MS}\t{len(jpeg)}\n")

    flac = Path(f"{prefix}-{sid}-raw8.flac")
    _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
          "-i", "anullsrc=r=16000:cl=7.1", "-t",
          f"{FLAC_FRAMES / SR:.3f}", "-c:a", "flac", str(flac)])
    _write_wav(Path(f"{prefix}-{sid}-mic.wav"), 0.2)
    _write_wav(Path(f"{prefix}-{sid}-aec.wav"), 0.1)
    return prefix


def _exists(prefix: str, sid: str, name: str) -> bool:
    return Path(f"{prefix}-{sid}-{name}").is_file()


def _mkv_audio_channels(path: str) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=channels", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    st = json.loads(out).get("streams", [])
    return int(st[0]["channels"]) if st else 0


def scenario(root: Path, sid: str, keep: bool) -> None:
    label = "默认：保留 flac + aec.wav" if keep else "关闭：只留 mkv"
    print(f"== {label}")
    prefix = _make_session(root, sid)
    rp._KEEP_RAW8 = keep
    rp._KEEP_AEC = keep
    rp._KEEP_WAV = False
    rp._KEEP_MJPEG = False
    try:
        out = rp.mux_raw_video(prefix, sid, raw8=f"{prefix}-{sid}-raw8.flac",
                               raw8_samples=FLAC_FRAMES)
    finally:
        rp._KEEP_RAW8 = True
        rp._KEEP_AEC = True

    check(bool(out) and Path(out).is_file(), f"mkv 已生成（{out}）")
    check(_mkv_audio_channels(out) == 8, "mkv 音轨是 8 声道")
    check(_exists(prefix, sid, "raw8.flac") == keep,
          f"raw8.flac {'保留' if keep else '已删'}")
    check(_exists(prefix, sid, "aec.wav") == keep,
          f"aec.wav {'保留' if keep else '已删'}")
    check(not _exists(prefix, sid, "mic.wav"), "mic.wav 已删")
    check(not _exists(prefix, sid, "raw.tsv"), "raw.tsv 已删")
    check(not _exists(prefix, sid, "raw.mjpeg"), "raw.mjpeg 已删")
    if keep:
        # 留下的 aec.wav 必须仍是合法 16k 单声道
        with wave.open(f"{prefix}-{sid}-aec.wav", "rb") as w:
            check(w.getframerate() == SR and w.getnchannels() == 1,
                  "aec.wav 是 16k 单声道")


def main() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("跳过：没有 ffmpeg/ffprobe")
        return
    with tempfile.TemporaryDirectory(prefix="muxkeep-") as td:
        root = Path(td)
        scenario(root, "s-keep01", keep=True)
        scenario(root, "s-drop01", keep=False)

    print()
    if _failures:
        print(f"[FAIL] {len(_failures)} 项未通过")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("[OK] 全部通过")


if __name__ == "__main__":
    main()
