# 06 — 智脑契约与可观测性

Type: task
Status: resolved
Blocked by: 01

## Goal

ANSWER 携带感知模式；快照与欢迎事件可区分模式和来源。

## Acceptance

- `on_answer` 载荷增加 `perception_mode`；非完整版下智脑不期待视觉描述。
- 快照顶层包含当前感知模式。
- 欢迎事件带 `greet_source`（auto / external）。
- 单测覆盖：ANSWER 载荷带模式、快照字段、问候来源。

## Notes

智脑侧的措辞调整不在本仓库范围。

## Result

- `AgentSink.on_answer` 载荷新增 `perception_mode`（三种模式都带）；智脑不用再从「视觉为空」反推模式。
- ANSWER 的 `vision` 证据只在完整版附带；人脸+语音与纯语音不带空对象冒充「看了」。
- 快照顶层新增 `perception_mode`；`session.greet_source` 保留 `auto` / `external`。
- 欢迎事件（`speak`）带 `greet_source`：自动欢迎 `auto`，外部请求 `external`。
- 单测：`tests/test_mode_observability.py` 4 条（三种模式 ANSWER 载荷、视觉按模式、快照顶层、自动欢迎来源）；IC 全量 378 条通过。
- 提交：子模块 `9b4848b`。
- 备注：host 到智脑的 gRPC `AgentAction` 暂无该字段——`agent_protocol/agent.proto` 要求与 openai-agent-demo 源逐字节一致，加字段需先在源仓库落地；本票只保证 IC 契约层携带。
