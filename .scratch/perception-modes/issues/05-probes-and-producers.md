# 05 — 判断服务强制依赖与采集端门控

Type: task
Status: resolved
Blocked by: 01

## Goal

三种模式都要求 StartLux；模式决定采集端是否启人脸、是否跑 Omni。

## Acceptance

- 判断服务不可用时启动报错，不再静默运行；显式关闭探针的开关改为启动期错误。
- 纯语音不初始化人脸、不解码视频、不跑 Omni；人脸+语音不跑 Omni。
- 环境变量与声明冲突时以模式为准，并记录告警。
- 单测覆盖：缺探针报错、模式驱动人脸/Omni 开关、冲突告警。

## Notes

中途服务掉线不在本票范围（编排服务报错即可）。

## Result

- 新增 `orchestrator/startup.py`：`ORCH_IC_DECISION_PROBE` 被显式关闭、StartLux 连不上或返回 5xx 时启动中止（`SystemExit(2)`），不再静默降级；4xx 视为服务在线。
- 新增 `orchestrator/perception.py`：`uses_face` / `uses_vision` / `wants_video_message` / `producer_conflicts` 纯函数，模式是采集端唯一依据。
- 纯语音不装人脸 worker，`video_face` / `video_omni` 在 base64 解码前丢弃（`video_dropped_by_mode` 计数）；人脸+语音与纯语音都不喂 Omni 帧、不换描述人设。
- 环境变量与模式冲突（`ORCH_ENABLE_FACE`、`ORCH_OMNI_VISION`、`ORCH_OMNI_DESCRIBE`）逐条告警，以模式为准。
- 单测：`orchestrator/tests/test_startup_and_producers.py` 8 条（关闭探针报错、不可达/5xx 报错、4xx 放行、模式→人脸/视觉/视频消息、冲突告警）。orchestrator 相关 31 条通过。
- 提交：`66ded2f`；`beb33e7` 修正 StartLux 默认地址 —— 启动检查复用 `interaction.decision_client.DEFAULT_BASE_URL`（`http://192.168.89.101:8094`），不再另抄一份 `127.0.0.1:8000` 的错误默认值。
