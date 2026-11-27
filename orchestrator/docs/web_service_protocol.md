# ASR Frontend WebSocket 协议

服务通过 `WS /ws/asr_frontend` 暴露近端、远端音频的流式 ASR 前端推理。
原始音频使用 binary frame 传输，控制消息使用 text JSON。

## 二进制帧

每条消息由 4 字节大端 `uint32` JSON header 长度、UTF-8 JSON header 和原始 payload 组成。
header 的 `slots` 使用 `name`、`dtype`、`shape`、`offset`、`length` 描述 payload 中的数组。

## 握手

客户端连接后首先发送：

```json
{
  "type": "hello",
  "service": "asr_frontend",
  "connection_id": "my-session-001",
  "options": {
    "enable_speech_enhancement": true,
    "enable_aec": true,
    "enable_speech_separation": false,
    "nearend_channels": null,
    "farend_channels": null,
    "se_channels": null,
    "enable_batch": false,
    "enable_perception": false
  }
}
```

`connection_id` 可省略，合法字符为 `[A-Za-z0-9_-]`，最长 64。服务端返回：

```json
{"type":"ready","service":"asr_frontend","connection_id":"my-session-001"}
```

当前只支持上述 SE+AEC pipeline，其他模型开关组合返回 `unsupported_pipeline`。

## 音频 chunk

binary frame header 示例：

```json
{
  "type": "chunk",
  "is_start": true,
  "is_end": false,
  "flush_buffer": false,
  "sampling_rate": 16000,
  "slots": [
    {"name":"nearend","dtype":"float32","shape":[4,8190],"offset":0,"length":131040},
    {"name":"farend","dtype":"float32","shape":[2,8190],"offset":131040,"length":65520}
  ]
}
```

- `nearend` 为 `(C,T)`；`farend` 可省略，省略时 AEC 直通。
- endpoint 接受 `float32`、`int16` 和 `float64`，并统一转为 `float32`。
- 空 `slots` 配合 `flush_buffer=true` 可在不结束 stream 的情况下刷出缓冲。
- 默认累积阈值为 0.3 秒，由 `WS_MIN_INFER_SEC` 配置；`is_end` 和 `flush_buffer` 不受阈值限制。

## 推理结果

结果同样为 binary frame：

```json
{
  "type":"result",
  "n_segments":1,
  "dtype":"float32",
  "segments":[{"shape":[3200],"offset":0,"length":12800}]
}
```

单次 chunk 可能返回零到多个 result。处理 `is_end=true` 后，服务端最终发送：

```json
{"type":"stream_end"}
```

连接不会自动关闭，可继续发送带 `is_start=true` 的新 stream。

## 流中感知查询

在 `hello.options` 中设置 `"enable_perception": true` 可为当前连接开启感知。音频发送期间，可在同一连接上穿插发送 JSON 文本查询帧。

```json
{"type":"get_perception_state","request_id":"q1","start_time_ms":0,"end_time_ms":300}
```

`request_id` 为非空字符串。时间从本轮近端音频的首样本算起，使用整数毫秒，满足 `0 <= start_time_ms < end_time_ms`，查询包含起点、截止到终点之前。

客户端按帧类型区分二进制音频结果和 `type: perception_state` 的 JSON 响应，并按 `request_id` 匹配查询。

| `status` | 含义 |
| --- | --- |
| `ok` | `state` 是感知结果，包含 `snr_db` 和 `noise.burst`。V1 或未开启感知时，`state` 为 `null`。 |
| `error` | `error` 是本次查询的错误信息，连接可继续送音和查询。 |

查询使用 `get_perception_state()` 的区间规则。终点超出缓存时截到缓存末尾，起点早于缓存时截到缓存开头。如果缓存到 300 ms，查询 `0–500 ms` 会分析 `0–300 ms`。一批音频进入流式推理后才纳入缓存，默认批次阈值为 300 ms。缓存为空或起点已到缓存末尾时，查询返回 `error`。`is_end` 后仍可查本轮音频，收到新的 `is_start` 或 `reset` 时会清除上一轮缓存。

## 控制与错误

支持 `ping`/`pong`、`reset`/`reset_ack` 和 `bye`。协议错误返回：

```json
{"type":"error","code":"invalid_frame","message":"..."}
```

协议错误关闭码为 1003，内部或推理异常关闭码为 1011。服务不内置鉴权，生产环境应由网关提供。

