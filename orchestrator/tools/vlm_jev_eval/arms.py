"""两条视觉状态链的评测封装。

* **A 臂**：``OmniClient`` + 线上 8 键提示词（``STATE_SYSTEM_PROMPT`` /
  ``TURN_INSTRUCTION``）→ ``parse_state`` 得 E0 中文文本。
* **B 臂**：同一批帧并行走
  - ``DESC_ONLY_*`` 的 Omni 短文本（FEATURE / ENV 两行），
  - ``POST :22520/v1/state``（``stage=full``，全枚举 + 置信度），
  再 ``merge_vision_text`` 合成一份 8 键快照（与 ``downstream.py`` 一致）。

每个 worker 持有一对 Omni WS 会话（A 一个、B 一个）。网关 ``--parallel 10``，
所以 ``--workers 3`` 时占 6 个 slot。

⚠️ 同一 WS 会话里 KV 会跨样本累积。``--reconnect-every``（默认 8）到点重连，
把跨样本污染限制在一个小窗口内 —— 评测不是线上链路，宁可多付几次握手。
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ...omni.client import OmniClient
from ...omni.describe import (DESC_ONLY_INSTRUCTION, DESC_ONLY_SYSTEM_PROMPT,
                             STATE_SYSTEM_PROMPT, TURN_INSTRUCTION,
                             parse_state)
from ...omni.state_schema import merge_vision_text
from .datasets import Sample

SR = 16000

VARIANTS = {
    "full": (STATE_SYSTEM_PROMPT, TURN_INSTRUCTION, None),
    "desc": (DESC_ONLY_SYSTEM_PROMPT, DESC_ONLY_INSTRUCTION, 32),
}


class _Collector:
    """收一轮回复：text delta 拼接 + ``response.done`` 全文。"""

    def __init__(self) -> None:
        self._delta = ""
        self.last_done = ""
        self.done_evt = asyncio.Event()

    def on_event(self, ev: Dict[str, Any]) -> None:
        t = ev.get("type")
        if t == "response.output.delta" and ev.get("kind") == "text":
            self._delta += ev.get("text") or ""
        elif t == "response.done":
            text = (ev.get("text") or self._delta or "").strip()
            self._delta = ""
            self.last_done = text
            self.done_evt.set()

    def begin(self) -> None:
        self._delta = ""
        self.last_done = ""
        self.done_evt.clear()


def _load_audio(path: Optional[str]) -> np.ndarray:
    if not path or not os.path.exists(path):
        return np.zeros(SR, dtype=np.float32)
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SR and data.size:
            idx = (np.arange(int(data.size * SR / sr)) * sr / SR).astype(int)
            data = data[np.clip(idx, 0, data.size - 1)]
        return data.astype(np.float32)
    except Exception as exc:  # noqa: BLE001
        print(f"[arms] 音频读取失败 {path}: {exc}", file=sys.stderr)
        return np.zeros(SR, dtype=np.float32)


async def _post_state(frames_b64: List[str], url: str,
                      slots: Optional[List[str]] = None,
                      timeout_s: float = 20.0) -> Dict[str, Any]:
    """``slots=[]`` = 问全套 16 题；给白名单则只问那几项（复刻线上配置）。"""
    body = json.dumps({"frames_b64": frames_b64, "stage": "full",
                       "slots": list(slots or [])}).encode()

    def _post() -> Dict[str, Any]:
        req = urllib.request.Request(url + "/v1/state", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return json.loads(r.read())

    last: Optional[Exception] = None
    for _ in range(3):
        try:
            return await asyncio.to_thread(_post)
        except (urllib.error.HTTPError, urllib.error.URLError, OSError) as exc:
            last = exc
            await asyncio.sleep(1.0)
    raise RuntimeError(f"state head 三次都失败: {last}")


def _same_shape(frames: List[str]) -> List[str]:
    """state head 的 video 分支要求两帧同尺寸，否则 flide 直接 502。

    只保留最后一张（最新的）—— 尺寸不同的多半是把两张不相干的图当窗口用了。
    """
    if len(frames) < 2:
        return frames
    try:
        import cv2
        shapes = []
        for f in frames:
            raw = np.frombuffer(base64.b64decode(f), np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            shapes.append(None if img is None else img.shape)
    except Exception:  # noqa: BLE001
        return frames[-1:]
    return frames if all(s == shapes[0] for s in shapes) else frames[-1:]


class Worker:
    """一个并发 worker：一对 Omni 会话 + 直接调 state head。"""

    def __init__(self, omni_url: str, state_url: str,
                 reconnect_every: int = 8,
                 state_slots: Optional[List[str]] = None) -> None:
        self.omni_url = omni_url
        self.state_url = state_url
        self.reconnect_every = reconnect_every
        #: 空 = 问全套；非空 = 复刻线上 ``ORCH_STATE_SLOTS`` 白名单
        self.state_slots = list(state_slots or [])
        self.col_full = _Collector()
        self.col_desc = _Collector()
        self.full: Optional[OmniClient] = None
        self.desc: Optional[OmniClient] = None
        self._recv: List[asyncio.Task] = []
        self._n = 0

    async def open(self) -> None:
        await self._spawn()

    async def _spawn(self) -> None:
        self.full = OmniClient(self.omni_url,
                               system_prompt=VARIANTS["full"][0],
                               on_event=self.col_full.on_event,
                               verify_ssl=False, turn_trigger="asr")
        self.desc = OmniClient(self.omni_url,
                               system_prompt=VARIANTS["desc"][0],
                               on_event=self.col_desc.on_event,
                               verify_ssl=False, turn_trigger="asr")
        await self.full.connect()
        await self.desc.connect()
        self._recv = [asyncio.create_task(self.full.recv_loop()),
                      asyncio.create_task(self.desc.recv_loop())]

    async def _teardown(self) -> None:
        for t in self._recv:
            t.cancel()
        for t in self._recv:
            try:
                await t
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        for c in (self.full, self.desc):
            if c is not None:
                try:
                    await c.close()
                except Exception:  # noqa: BLE001
                    pass
        self._recv = []

    async def close(self) -> None:
        await self._teardown()

    async def maybe_reconnect(self) -> None:
        self._n += 1
        if self.reconnect_every > 0 and self._n % self.reconnect_every == 0:
            await self._teardown()
            await self._spawn()

    # ------------------------------------------------------------------ #

    async def _push(self, omni: OmniClient, sample: Sample) -> List[str]:
        """把帧 + 音频喂进去；返回实际进了 KV 的帧（给 state head 用）。

        ``push_audio`` 按 1s 聚合后才真正发一帧，所以**帧数不能超过音频秒数**：
        取 ``max(帧数, 音频秒数, 1)``，不够的用静音补齐 —— 否则第二张图
        永远上不去（MERCI 很多窗口只有 1~2s 音频）。
        """
        jpegs = []
        for p in sample.frames:
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    jpegs.append(fh.read())
        audio = _load_audio(sample.audio)
        n_audio = int(np.ceil(audio.size / SR)) if audio.size else 0
        chunks = max(len(jpegs), n_audio, 1)
        for i in range(chunks):
            seg = audio[i * SR:(i + 1) * SR]
            if seg.size < SR:
                seg = np.pad(seg, (0, SR - seg.size))
            if i < len(jpegs):
                omni.offer_frame(jpegs[i])
            await omni.push_audio(seg)
        if not jpegs:          # 没有帧也要占位，否则 trigger 不会带图
            omni.offer_frame(b"")
        b64 = omni.recent_frames_b64(2)
        return _same_shape(b64)

    async def run_a(self, sample: Sample) -> Dict[str, Any]:
        """A 臂：8 键文本（E0）。"""
        self.col_full.begin()
        t0 = time.monotonic()
        b64 = await self._push(self.full, sample)
        ok = await self.full.trigger_reply(TURN_INSTRUCTION)
        text = ""
        if ok:
            try:
                await asyncio.wait_for(self.col_full.done_evt.wait(), timeout=40)
                text = self.col_full.last_done
            except asyncio.TimeoutError:
                text = ""
        return {"text": text, "frames_b64": b64,
                "ms": int((time.monotonic() - t0) * 1000)}

    async def run_b(self, sample: Sample) -> Dict[str, Any]:
        """B 臂：desc-only 文本 + OneJev E2，并行。"""
        self.col_desc.begin()
        t0 = time.monotonic()
        b64 = await self._push(self.desc, sample)
        st_task = asyncio.create_task(
            _post_state(b64, self.state_url, self.state_slots))

        ok = await self.desc.trigger_reply(DESC_ONLY_INSTRUCTION,
                                          max_new_tokens=32)
        text = ""
        if ok:
            try:
                await asyncio.wait_for(self.col_desc.done_evt.wait(), timeout=40)
                text = self.col_desc.last_done
            except asyncio.TimeoutError:
                text = ""
        e2: Dict[str, Any] = {}
        try:
            e2 = (await asyncio.wait_for(st_task, timeout=40)).get("state") or {}
        except Exception as exc:  # noqa: BLE001
            print(f"[arms] state 失败 {sample.sample_id}: {exc}", file=sys.stderr)
        return {"text": text, "e2": e2, "frames_b64": b64,
                "ms": int((time.monotonic() - t0) * 1000)}


def split_merged(result: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """B 臂输出 → (desc 文本 8 键, E2)。"""
    return parse_state(result.get("text") or ""), result.get("e2") or {}


def merged_state(result: Dict[str, Any]) -> Dict[str, str]:
    """与线上一致：desc 文本 + E2 合成一份 8 键（E1 字符串）。"""
    desc, e2 = split_merged(result)
    return merge_vision_text(desc, e2)


__all__ = ["Worker", "VARIANTS", "merged_state", "split_merged"]
