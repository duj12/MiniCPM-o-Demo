"""人脸音频门控契约探针：抽一帧真实 MJPEG，配音频打几次 detect。

两种契约（见 ``orchestrator/docs/CLIENT_INTEGRATION_CASTASD.md``）：

  · 默认 —— 8768/8769：``pcm8_base64``（8 声道裸 PCM，100ms/块）；
  · ``--wav`` —— 8773 CAST-ASD：``wav_base64``（40ms 单声道 WAV，25fps 节奏）。

用法：
    python probe_face8768.py <face.mjpeg> [base_url]
    python probe_face8768.py <face.mjpeg> http://192.168.89.106:8773 --wav
"""
from __future__ import annotations

import base64
import io
import json
import sys
import urllib.error
import urllib.request
import wave

import numpy as np

SR = 16000
NCH = 8
BLOCK = 1600          # 100ms
WAV_SLICE = 640       # 40ms，与 25fps 视频节拍一致


def first_jpeg(path: str) -> bytes:
    raw = open(path, "rb").read()
    i = raw.find(b"\xff\xd8")
    j = raw.find(b"\xff\xd9", i)
    return raw[i:j + 2]


def make_pcm(seed: int, amp: int = 200) -> np.ndarray:
    """8 声道交错 int16：ch2-5 放一点噪声（模拟近场麦），ch6-7 静音。"""
    rng = np.random.default_rng(seed)
    x = np.zeros((BLOCK, NCH), dtype=np.int16)
    x[:, 2:6] = rng.integers(-amp, amp, size=(BLOCK, 4))
    return x.reshape(-1)


def make_wav_b64(pcm_mono: np.ndarray) -> str:
    """单声道 int16 → 标准 RIFF/WAVE Base64（16k/16bit，8773 文档 §3）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(np.asarray(pcm_mono, dtype="<i2").tobytes())
    return base64.b64encode(buf.getvalue()).decode()


def post(url: str, payload: dict) -> tuple[int, str]:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read().decode()[:600]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:600]


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_wav = "--wav" in sys.argv[1:]
    jpeg_path = args[0]
    base = (args[1] if len(args) > 1
            else ("http://192.168.89.106:8773" if use_wav
                  else "http://192.168.89.106:8768"))
    jpeg_b64 = base64.b64encode(first_jpeg(jpeg_path)).decode()
    sid = "probe-wav" if use_wav else "probe-8pcm"

    if use_wav:
        n = max(1, int(np.ceil(0.2 * SR / WAV_SLICE)))   # 200ms ≈ 5 帧
        rng = np.random.default_rng(0)
        for i in range(n):
            start_us = i * 40_000
            end_us = (i + 1) * 40_000
            tone = rng.integers(-200, 200, size=WAV_SLICE).astype("<i2")
            payload = {
                "session_id": sid,
                "timestamp_us": end_us,
                "frame_jpeg_b64": jpeg_b64,
                "wav_base64": make_wav_b64(tone),
                "wav_timestamp_us": start_us,
            }
            code, text = post(f"{base}/face/detect", payload)
            print(f"--- frame {i}: wav@{start_us}us frame@{end_us}us -> {code}")
            print(text)
    else:
        for i in range(3):
            start_us = i * 100_000
            end_us = (i + 1) * 100_000
            payload = {
                "session_id": sid,
                "timestamp_us": end_us,
                "frame_jpeg_b64": jpeg_b64,
                "pcm8_base64": base64.b64encode(
                    make_pcm(i).tobytes()).decode(),
                "pcm8_timestamp_us": start_us,
            }
            code, text = post(f"{base}/face/detect", payload)
            print(f"--- block {i}: pcm8@{start_us}us frame@{end_us}us -> {code}")
            print(text)

    print("--- close")
    print(post(f"{base}/face/close", {"session_id": sid}))


if __name__ == "__main__":
    main()
