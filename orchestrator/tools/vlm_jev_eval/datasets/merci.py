"""MERCI-plus：``EMOTION.visual``（7 类 FER，4 类可映射）。

每个 turn 的 ``[t_start_sec, t_end_sec]`` 里取 ``--windows`` 个双帧窗口
（默认 1 个，避免把 1205 条放大成 3600 条），帧与音频都从
``media/<session>/whole_video.mp4`` / ``audio.wav`` 现切。

注意：

* ``utterance_audio`` 字段全为空 ⇒ 音频必须按时间戳切；
* 官方 test split 只有 3 个 session / 96 turn（80 neutral），
  per-class 指标没意义，所以同时支持 ``--split all``；
* disgust / fear 在 schema 里没有对应枚举 ⇒ ``UNMAPPABLE``，不计分。
"""
from __future__ import annotations

import glob
import json
import os
import random
import subprocess
from typing import Any, Dict, Iterator, List, Optional

from . import Sample, require
from ..mapping import MERCI_EMOTION, UNMAPPABLE

MAX_WINDOW_S = 20.0
FPS_AFTER_GAP = 1.0


def _field(row: Dict[str, Any], *names: str) -> Any:
    for n in names:
        if row.get(n) not in (None, ""):
            return row[n]
    return None


def _read_split(path: str) -> Optional[set]:
    """``split.json`` → test 的 session id 集合（兼容多种写法）。"""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    # 官方 split.json 用的是 ``test_session_ids``（实测），旧写法也认
    for key in ("test_session_ids", "test", "Test", "TEST"):
        val = data.get(key) if isinstance(data, dict) else None
        if val:
            return set(map(str, val))
    return None


def _frames(video: str, outdir: str, ts: List[float], tag: str) -> List[str]:
    paths = []
    for i, t in enumerate(ts):
        out = os.path.join(outdir, f"{tag}_f{i}.jpg")
        if not os.path.exists(out):
            cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{max(t,0):.3f}",
                   "-i", video, "-frames:v", "1",
                   "-vf", "scale='min(640,iw)':-2", out]
            subprocess.run(cmd, check=False)
        if os.path.exists(out) and os.path.getsize(out) > 0:
            paths.append(out)
    return paths


def _audio(wav: str, outdir: str, t0: float, t1: float, tag: str) -> Optional[str]:
    out = os.path.join(outdir, f"{tag}_a.wav")
    if os.path.exists(out):
        return out
    dur = min(max(t1 - t0, 0.2), 8.0)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{max(t0,0):.3f}",
           "-t", f"{dur:.3f}", "-i", wav, "-ac", "1", "-ar", "16000", out]
    subprocess.run(cmd, check=False)
    return out if os.path.exists(out) and os.path.getsize(out) > 0 else None


def iter_samples(root: str, limit: int = 1205, seed: int = 0,
                 split: str = "all", windows: int = 1,
                 **_kw: Any) -> Iterator[Sample]:
    base = os.path.join(root, "merci_plus")
    turns_path = None
    for cand in ("data/turns_user.jsonl", "data/turns.jsonl"):
        p = os.path.join(base, cand)
        if os.path.exists(p):
            turns_path = p
            break
    require(turns_path or os.path.join(base, "data/turns_user.jsonl"),
            "MERCI turn 标注")

    test_sessions = _read_split(os.path.join(base, "benchmarks", "split.json")) \
        if split == "test" else None

    rows: List[Dict[str, Any]] = []
    with open(turns_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("role") and row.get("role") != "user":
                continue
            emo = _field(row, "emotion_visual", "emotion")
            if not emo:
                continue
            sess = str(_field(row, "session_id", "session", "participant",
                              "participant_id") or "")
            if not sess:
                continue
            if test_sessions is not None and sess not in test_sessions:
                continue
            rows.append(row)

    rng = random.Random(seed)
    if limit and len(rows) > limit:
        rows = rng.sample(rows, limit)

    cache = os.path.join(base, ".cache_frames")
    os.makedirs(cache, exist_ok=True)

    for idx, row in enumerate(rows):
        sess = str(_field(row, "session_id", "session", "participant",
                          "participant_id"))
        media = os.path.join(base, "media", sess)
        video = os.path.join(media, "whole_video.mp4")
        wav = os.path.join(media, "audio.wav")
        if not os.path.exists(video):
            continue
        t0 = float(_field(row, "t_start_sec", "start", "start_sec") or 0.0)
        t1 = float(_field(row, "t_end_sec", "end", "end_sec") or (t0 + 2.0))
        t1 = min(t1, t0 + MAX_WINDOW_S)
        if t1 - t0 < 0.3:
            t1 = t0 + 0.3

        emo_raw = str(_field(row, "emotion_visual", "emotion")).lower()
        emo_map = MERCI_EMOTION.get(emo_raw, UNMAPPABLE)
        gt: Dict[str, Any] = {"EMOTION.visual": emo_map}
        quality = {"EMOTION.visual": "exact"}
        if emo_map == UNMAPPABLE:
            quality["EMOTION.visual"] = "unmappable"

        n_win = max(1, int(windows))
        for w in range(n_win):
            if n_win == 1:
                a = t0 + 0.35 * (t1 - t0)
            else:
                a = t0 + (w + 0.5) * (t1 - t0) / n_win
            b = min(a + FPS_AFTER_GAP, t1)
            tag = f"{sess}_{idx}_{w}".replace("/", "_")
            frames = _frames(video, cache, [a, b], tag)
            if not frames:
                continue
            audio = _audio(wav, cache, a, b, tag) \
                if os.path.exists(wav) else None
            yield Sample(
                sample_id=f"merci:{sess}:{idx}:w{w}", dataset="merci",
                frames=frames, audio=audio, gt=gt, quality=quality,
                meta={"session": sess, "t0": t0, "t1": t1,
                      "emotion_raw": emo_raw,
                      "text": _field(row, "content", "text", "utterance",
                                    "transcript")},
            )


__all__ = ["iter_samples"]
