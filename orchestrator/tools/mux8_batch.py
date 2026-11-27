#!/usr/bin/env python3
"""把已录好的 ``-raw.mkv`` 的音轨换成 8 声道原始输入，输出到独立目录。

老录制的 ``-raw.mkv`` 里只有一条**单声道 AEC 音轨**（改动二之前的行为），
而 ``-raw8.flac``（16k / s16le 8ch）还留在旁边。replay 要复现真 AEC 就得
吃 8 声道原始输入 —— 这里把两者合成一份新的 mkv：

  · 视频 ``-c:v copy``（帧字节与录制时逐字节一致）；
  · 音频 ``-c:a copy``（FLAC 样本逐位不变，不重编码）；
  · **源文件只读**，输出写到 ``--out`` 目录，同名 ``<sid>-raw.mkv``。

每份产出都做三项校验，任一不过就算失败（源文件保留）：
  ① 输出恰有 1 条视频流（mjpeg）且 1 条 8 声道音轨；
  ② 解码后的音轨采样数 == flac 帧数（``-c:a copy`` 本该逐样本相等）；
  ③ 视频时长与源 mkv 相差 ≤ 0.2s。

用法：
    python -m orchestrator.tools.mux8_batch --src <dir> --out <dir> \\
        s-0f504c68e07f s-98b270813401 ...
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SR = 16000
BYTES_PER_SAMPLE_8CH = 16          # 8ch × int16


def _probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def _audio_streams(info: dict) -> list:
    return [s for s in info.get("streams", [])
            if s.get("codec_type") == "audio"]


def _video_streams(info: dict) -> list:
    return [s for s in info.get("streams", [])
            if s.get("codec_type") == "video"]


def _duration(info: dict) -> float:
    try:
        return float(info.get("format", {}).get("duration", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _decoded_bytes(path: Path) -> int:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path),
         "-map", "0:a:0", "-f", "s16le", "-"],
        capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode()[-300:])
    return len(proc.stdout)


def mux_one(src_dir: Path, out_dir: Path, sid: str) -> str:
    mkv = src_dir / f"{sid}-raw.mkv"
    flac = src_dir / f"{sid}-raw8.flac"
    out = out_dir / f"{sid}-raw.mkv"
    if not mkv.is_file() or not flac.is_file():
        return f"SKIP 缺文件（{mkv.name}={mkv.is_file()} {flac.name}={flac.is_file()}）"

    fi = _probe(flac)
    fa = _audio_streams(fi)
    if len(fa) != 1 or int(fa[0].get("channels", 0)) != 8:
        return f"SKIP raw8 不是单条 8 声道 FLAC（{fa and fa[0].get('channels')}）"
    flac_frames = int(round(_duration(fi) * SR))
    if flac_frames <= 0:
        return "SKIP raw8 时长读不到"

    mi = _probe(mkv)
    if not _video_streams(mi):
        return "SKIP 源 mkv 没有视频流"
    src_video_s = _duration(mi)

    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-i", str(mkv), "-i", str(flac),
           "-map", "0:v", "-map", "1:a",
           "-c:v", "copy", "-c:a", "copy",
           "-metadata:s:a:0", "title=raw8",
           "-f", "matroska", str(out)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        out.unlink(missing_ok=True)
        return f"FAIL ffmpeg: {proc.stderr.decode()[-300:]}"

    # ① 流结构
    oi = _probe(out)
    va, aa = _video_streams(oi), _audio_streams(oi)
    if len(va) != 1 or len(aa) != 1 or int(aa[0].get("channels", 0)) != 8:
        return (f"FAIL 结构不对：v={len(va)} a={len(aa)} "
                f"ch={aa and aa[0].get('channels')}")
    if int(aa[0].get("sample_rate", 0)) != SR:
        return f"FAIL 采样率 {aa[0].get('sample_rate')} != {SR}"

    # ② 音轨采样数
    got = _decoded_bytes(out) // BYTES_PER_SAMPLE_8CH
    if abs(got - flac_frames) > 1:
        return f"FAIL 音轨采样数 {got} != flac {flac_frames}"

    # ③ 视频时长
    dv = abs(_duration(oi) - src_video_s)
    if src_video_s > 0 and dv > 0.2:
        return f"FAIL 视频时长漂移 {dv:.2f}s（{src_video_s:.2f} → {_duration(oi):.2f}）"

    return (f"OK   {out.stat().st_size / 1e6:.1f}MB  音频 {got / SR:.2f}s "
            f"（flac {flac_frames / SR:.2f}s）  视频 {_duration(oi):.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=".",
                    help="含 <sid>-raw.mkv / <sid>-raw8.flac 的目录")
    ap.add_argument("--out", default="agv-8ch", help="输出目录")
    ap.add_argument("sids", nargs="+", help="会话 id（可带或不带 s- 前缀）")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bad = 0
    for raw in args.sids:
        sid = raw if raw.startswith("s-") else f"s-{raw}"
        msg = mux_one(src, out_dir, sid)
        print(f"{sid:22s} {msg}", flush=True)
        if not msg.startswith("OK"):
            bad += 1
    print(f"\n共 {len(args.sids)} 场：{len(args.sids) - bad} 成功 / {bad} 未成功"
          f"（输出 {out_dir}）")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
