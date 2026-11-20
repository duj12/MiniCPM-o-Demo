# 06 — 智脑契约与可观测性

Type: task
Status: open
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
