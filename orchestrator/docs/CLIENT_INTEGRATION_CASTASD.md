# 客户端接入：CAST-ASD 实时说话门控 + 身份识别（8773 WAV）

> 服务地址：`http://192.168.89.106:8773`（GPU 6）  
> 协议契约：`speaking_contract = "joint-v1"`（主说话人单人输出 + 身份识别 + `/face/features`）  
> 参考对比：原 `8768`（[`deploy/audio-gate-106/CLIENT_INTEGRATION.md`](../../deploy/audio-gate-106/CLIENT_INTEGRATION.md)）

## 1. 与 `8768` 的差异（最小迁移成本）

| 对比项 | 原 `8768`（`g1-face` 8PCM） | 新 `8773`（`g1-face-asd` · `CAST-ASD`） | 调用方改动 |
| --- | --- | --- | --- |
| 服务地址 | `http://192.168.89.106:8768` | `http://192.168.89.106:8773` | **改 URL 端口为 `8773`** |
| HTTP / WS 路由 | `GET /health`<br>`POST /face/open`<br>`POST /face/detect`<br>`POST /face/reset`<br>`POST /face/close`<br>`POST /face/features`<br>`WS /face/stream` | **全部保留，100% 同路径同语义** | 无需改动 |
| `detect` 音频输入 | `pcm8_base64` + `pcm8_timestamp_us`（8 声道裸 PCM） | **`wav_base64` + `wav_timestamp_us`**（标准 RIFF/WAVE，推荐 1 声道 16 kHz 16-bit WAV；也兼容 8 声道 WAV 自动取索引 2 近场麦） | **仅改这 2 个字段名与封装格式** |
| 因果与连续性约束 | 半开区间 `pcm8_end_us <= timestamp_us`，块间连续误差 `<= 1 µs` | 完全一致：`wav_end_us <= timestamp_us`，块间连续误差 `<= 1 µs` | 无需改动 |
| 说话门控内核 | Landmark + LipFsm + FSMN-VAD | **CAST-ASD（Mimi 流式 + BlazeFace，零 Landmark）+ `fsmn \|\| energy` VAD**（AGV-42 `F1=82.07%` / `FPR=2.02%`） | 无需改动 |
| 主说话人选择与换人 | 单主说话人输出（Switch A 2s / Switch B 1s） | **完全沿用同套单主说话人选人与换人逻辑（Switch A 2000 ms `0.50x~1.20x` / Switch B 1000 ms `>1.20x`）** | 无需改动 |
| 身份识别 | 内置库 `face_db.npz`（`allow_enroll=false`）+ `face_features_b64` + `POST /face/features` | **完全同模型（`buffalo_l` GPU）同内置库（`face_db.npz`，11 人）+ `face_features_b64` + `POST /face/features`** | 无需改动 |
| 响应 JSON 结构 | 19 个顶层字段 + 18 个 `state` 字段 + `joint-v1` 原子不变式 | **完全不变**（诊断扩展在 `raw.asd`） | 无需改动 |
| 最大并发会话 | 4 路（`max_sessions=4`） | **8 路**（`max_sessions=8`，TTL 300 s） | — |

接入 `8773` 时，调用方只需修改：
1. 将服务地址指向 `http://192.168.89.106:8773`（WebSocket 为 `ws://192.168.89.106:8773/face/stream?session_id=<sid>`）。
2. 将每次 `/face/detect` 或 WebSocket `detect` 消息中的 `pcm8_base64` / `pcm8_timestamp_us` 替换为 **`wav_base64` / `wav_timestamp_us`**。

服务端**不会**在缺少音频或音频不合规时静默降级为纯视觉门控，缺少音频字段将返回 HTTP `422`。

---

## 2. 联调前自检

```bash
curl -fsS http://192.168.89.106:8773/health
```

确认返回中包含：
- `"ok": true`
- `"model": "castasd"`
- `"speaking_contract": "joint-v1"`
- `"input_audio_format": "wav_16k_int16"`
- `"identity_enabled": true`、`CUDAExecutionProvider` 在 `"identity_providers"` 中、`identity_db_identities > 0`

---

## 3. 音频输入格式（`wav_base64` 与 `wav_timestamp_us`）

`wav_base64` 必须是完整合法的 **RIFF/WAVE（16 kHz、16-bit 有符号小端 PCM、未压缩 `NONE`）** 二进制内容的标准 Base64 编码：

- **声道数**：
  - **推荐 1 声道（Mono）**：直接送入 CAST-ASD 与双源 VAD，每 40 ms 仅 `1324` 字节（44B WAV 头 + 640×2B PCM），网络带宽只有 8PCM 的 1/8。
  - **兼容多声道（如 8 声道 WAV）**：服务端按 `channel_index`（默认 `2`，对应近场主麦）自动提取单声道。
- **单块采样数**：`1 <= nframes <= 16000`（`<= 2 MB`）。推荐按 25 fps 视频节奏每帧随带 `40 ms`（`640` samples）。
- **严格因果区间与连续性**：

```text
duration_us = nframes * 1_000_000 // 16000
wav_end_us  = wav_timestamp_us + duration_us

要求 1（半开因果区间）：wav_end_us <= timestamp_us   （不能包含当前视频帧时间戳之后的未来音频）
要求 2（块间连续）：   abs(当前帧 wav_timestamp_us - 上一帧 wav_end_us) <= 1 µs
要求 3（时间单调）：   当前帧 timestamp_us >= 上一帧 timestamp_us
```

> 同一个 `session_id` 的 `/face/detect` 请求必须严格按时间串行发送；不要重复发送同一段 WAV，也不要跳块。

---

## 4. HTTP 接口详情

### 4.1 会话预创建：`POST /face/open`

建议推流前调用一次（幂等，若 session 已存在则直接返回 ready）：

```json
POST http://192.168.89.106:8773/face/open
Content-Type: application/json

{
  "session_id": "meeting-001"
}
```

响应：

```json
{
  "ok": true,
  "ready": true,
  "session_id": "meeting-001",
  "speaking_contract": "joint-v1",
  "recording_contract": "session-v2-wav"
}
```

### 4.2 单帧检测与说话/身份判定：`POST /face/detect`

#### 请求体

```json
{
  "session_id": "meeting-001",
  "timestamp_us": 40000,
  "frame_jpeg_b64": "<本帧 JPEG Base64>",
  "wav_base64": "<本帧 40ms 16kHz 16-bit WAV Base64>",
  "wav_timestamp_us": 0
}
```

可选字段：
- `t_ms`：`timestamp_us` 缺省时的毫秒替代字段（`timestamp_us = t_ms * 1000`）。
- `audio_wav_b64` / `audio_timestamp_us`：分别兼容作 `wav_base64` / `wav_timestamp_us` 的别名。
- `face_features_b64`（可选，`list[str]`，最多 256 条）：每条为 512 维 L2 归一化 `float32` 小端向量（2048 字节 Base64，可由 `POST /face/features` 提取）。
  - 省略或传 `null`：保持当前会话已有候选库配置（默认使用服务端内置 `face_db.npz`）。
  - 传空数组 `[]`：清空外部候选库，切回内置 `face_db.npz`。
  - 传非空列表：替换为外部候选库，后续返回将通过 `best_match_index`、`similarity`、`confidence`、`state.identity_external=true` 给出匹配下标。

#### 响应体（与 `8768` 19 + 18 字段契约完全一致）

```json
{
  "session_id": "meeting-001",
  "timestamp_us": 1200000,
  "rc": 0,
  "slot": 30,
  "valid": true,
  "box": [128.0, 96.0, 264.0, 232.0],
  "score": 0.9241,
  "speaking": true,
  "lip_state": "SPEAKING",
  "reference_valid": true,
  "lip_ref_f16_b64": "<112x112 float16 小端嘴部参考 Base64>",
  "dwell_ms": 1200,
  "identity": {
    "uid": "0f2e...",
    "name": "张三",
    "confidence": "HIGH",
    "state": "recognized",
    "source_timestamp_us": 1000000
  },
  "best_match_index": null,
  "similarity": 0.7182,
  "confidence": "HIGH",
  "state_fresh": true,
  "state": {
    "timestamp_us": 1200000,
    "frame_index": 30,
    "face_present_confidence": "HIGH",
    "lip_speaking_confidence": "HIGH",
    "track_id": "1000000",
    "dwell_ms": 1200,
    "speaking_retract_dwell_ms": null,
    "bbox_area_ratio": 0.0602,
    "identity_id": "0f2e...",
    "identity_confidence": "HIGH",
    "display_name": "张三",
    "identity_source_timestamp_us": 1000000,
    "identity_external": false,
    "identity_similarity": 0.7182,
    "best_match_index": null,
    "identity_state": "recognized",
    "slot": 30,
    "state_seq": 14
  },
  "raw": {
    "timestamp_us": 1200000,
    "slot": 30,
    "face": {"valid": true, "left": 128.0, "top": 96.0, "right": 264.0, "bottom": 232.0, "score": 0.9241},
    "speaking": true,
    "lip_state": "SPEAKING",
    "reference_valid": true,
    "state": { "...": "同上 state 对象" },
    "rc": 0,
    "best_match_index": null,
    "similarity": 0.7182,
    "confidence": "HIGH",
    "asd": {
      "model": "castasd",
      "score": 0.784,
      "raw_score": 0.784,
      "threshold": 0.5,
      "updated": true,
      "switched": false,
      "visible_face_count": 2,
      "vad_mode": "open_only",
      "vad_source": "vad",
      "vad_speech": true,
      "fsmn_speech": true,
      "energy_speech": true,
      "timing_ms": {"decode": 1.1, "blazeface": 6.4, "audio": 0.2, "vad": 0.8, "model": 17.5, "postproc": 0.1, "total": 26.5}
    }
  }
}
```

#### `joint-v1` 说话门控原子派生约束

`speaking` 是唯一最终说话结论，`lip_state` 与 `state.lip_speaking_confidence` 严格由同一状态原子派生：

| `speaking` | `lip_state` | `state.lip_speaking_confidence` |
| --- | --- | --- |
| `false` | `SILENT` | `LOW` |
| `true` | `MEDIUM` | `MEDIUM` |
| `true` | `SPEAKING` | `HIGH` |

硬性不变式：`speaking == false` 时必然 `lip_state == "SILENT"` 且 `state.lip_speaking_confidence == "LOW"`。多人场景下顶层字段及 `state` 始终只输出当前**主说话人**，发生换人时 `state.track_id` 递增、`state.dwell_ms` 归零重建、且上一人的 `identity` 立即清空避免串名。

### 4.3 重置与关闭会话：`POST /face/reset`、`POST /face/close`

```json
POST http://192.168.89.106:8773/face/reset
{"session_id": "meeting-001"}
```

- `/face/reset`：清空时序缓存、VAD 状态、主目标跟踪器与外部特征状态，允许从新的 `wav_timestamp_us` 重新推流（成功返回 `{"ok": true, "session_id": "..."}`；未知 `session_id` 返回 `404`）。
- `/face/close`：释放模型状态、停止后台识别线程、封存录制 WAV 与校验文件（成功返回 `{"ok": true, "session_id": "..."}`；未知 `session_id` 返回 `404`）。

### 4.4 离线注册提特征：`POST /face/features`

与 `8768` 完全一致，支持 **JPEG 图片列表** 或 **MP4 短视频（二选一）**：

```json
// 方式 A：传入多张 JPEG 图片（1..32 张）
{
  "images_jpeg_b64": ["<JPEG Base64 1>", "<JPEG Base64 2>"]
}

// 方式 B：传入 MP4 视频（<= 6s，<= 1920x1080，<= 30fps，<= 256MB）
{
  "video_b64": "<MP4 Base64>",
  "video_target_frames": 24
}
```

响应结构与 `8768` 完全兼容，返回最多 2 条通过严格正脸质量检查的特征向量（`results[*].feature_f32_b64` 为 512 维 float32 Base64，可直接传入 `/face/detect` 的 `face_features_b64`）。

---

## 5. WebSocket 流式接口：`WS /face/stream?session_id=<sid>`

连接 `ws://192.168.89.106:8773/face/stream?session_id=meeting-001` 后：
1. 服务端首条下发：`{"op": "ready", "session_id": "meeting-001"}`
2. 客户端上行 JSON（单次 1 帧，同 HTTP `/face/detect` 字段；缺省 `op` 即视为 `"detect"`）：
   - 检测：`{"op": "detect", "timestamp_us": 40000, "frame_jpeg_b64": "...", "wav_base64": "...", "wav_timestamp_us": 0}`，服务端返回与 `/face/detect` 完全一致的结果 JSON。
   - 心跳：`{"op": "ping"}` -> `{"op": "pong", "session_id": "..."}`
   - 重置：`{"op": "reset"}` -> `{"op": "reset", "ok": true, "session_id": "..."}`
   - 关闭：`{"op": "close"}` -> `{"op": "close", "ok": true, "session_id": "..."}` 后断开
   - 协议异常：服务端发送 `{"op": "error", "session_id": "...", "detail": "...", "status": 422}` 并关闭连接。

---

## 6. 常见错误码

| HTTP 状态码 | 原因说明 |
| --- | --- |
| `400` | 非法 JSON、Base64 格式无效、JPEG 或 WAV 容器无法解码/数据截断 |
| `404` | `/face/reset` 或 `/face/close` 指定的 `session_id` 不存在 |
| `409` | 对已关闭会话发请求、`timestamp_us` 倒退、或 `wav_timestamp_us` 与上一块 `wav_end_us` 不连续（误差 > 1 µs） |
| `413` | JPEG (> 8 MB)、WAV (> 2 MB) 或 `/face/features` 视频 (> 256 MB) 超限 |
| `422` | 缺少必填字段、WAV 非 16 kHz / 非 16-bit PCM、WAV 结束时间晚于 `timestamp_us`（未来音频）、`face_features_b64` 维度/长度不合法、视频多目标切轨或超规格 |
| `503` | 并发 session 达到上限（`max_sessions=8`） |

---

## 7. 最小 Python 调用示例（将 8PCM 替换为 1ch WAV）

```python
import base64
import io
import wave
import numpy as np
import requests

BASE_URL = "http://192.168.89.106:8773"
SESSION_ID = "demo-colleague-01"


def pcm_to_wav_b64(pcm_int16: np.ndarray, sample_rate: int = 16000) -> str:
    """将 16kHz int16 单声道（或 NxC）PCM 封装为标准 WAV Base64。"""
    arr = np.asarray(pcm_int16, dtype="<i2")
    channels = 1 if arr.ndim == 1 else arr.shape[1]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.ascontiguousarray(arr).tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


# 1. 预创建会话
requests.post(f"{BASE_URL}/face/open", json={"session_id": SESSION_ID}, timeout=5).raise_for_status()

# 2. 按 25 fps 连续推流（每帧 40ms = 640 samples）
for i in range(50):
    wav_ts_us = i * 40_000
    video_ts_us = (i + 1) * 40_000  # 严格保证 wav_end_us <= video_ts_us
    pcm_40ms = get_mono_pcm_640_samples(i)       # np.ndarray shape (640,), int16
    jpeg_bytes = get_jpeg_frame_bytes(i)         # bytes

    resp = requests.post(
        f"{BASE_URL}/face/detect",
        json={
            "session_id": SESSION_ID,
            "timestamp_us": video_ts_us,
            "frame_jpeg_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
            "wav_base64": pcm_to_wav_b64(pcm_40ms, 16000),
            "wav_timestamp_us": wav_ts_us,
        },
        timeout=5,
    )
    resp.raise_for_status()
    out = resp.json()
    print(i, "valid=", out["valid"], "speaking=", out["speaking"],
          "lip_state=", out["lip_state"], "identity=", out["identity"])

# 3. 结束会话
requests.post(f"{BASE_URL}/face/close", json={"session_id": SESSION_ID}, timeout=5)
```

---

## 8. 联调录盘与排障路径

`8773` 默认开启每帧请求摘要与完整会话输入输出录盘，联调出现偏差时可按 `session_id` 在 NAS 上直接取回原帧与 WAV 音频：

- 106 服务器路径：`/mnt/nas/megastore2/SHARE/106-castasd-debug/`
- Windows 共享路径：`\\192.168.89.34\data\megastore2\SHARE\106-castasd-debug\`
  - `logs/service-8773.log`：服务运行日志
  - `recordings/_requests/requests-YYYYMMDD.jsonl`：每次 HTTP/WS 请求摘要、状态码与耗时
  - `recordings/<UTC>_<pid>_<session_id>/`：`video.mjpeg`、`audio.wav`、`frames.tsv`、`results.jsonl`、`events.jsonl`
