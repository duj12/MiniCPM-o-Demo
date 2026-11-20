# 01 — PerceptionMode 与会话级装配

Type: task
Status: resolved
Blocked by: none

## Goal

把感知模式变成一等配置：枚举、会话状态、引擎构造、客户端声明、环境变量覆盖、就绪回显、快照可见。

## Acceptance

- `PerceptionMode` 取值为 `full` / `face_voice` / `voice_only`；解析非法值回落 `full`；能回答「有没有人脸」「有没有视觉」。
- 会话状态携带模式；结束重置会话后模式不变。
- 引擎接受并暴露模式；现有单测不受影响（缺省完整版）。
- 客户端 hello 的 `caps` 可声明 `perception_mode`；`ORCH_PERCEPTION_MODE` 覆盖并记录一条日志；就绪消息回显生效值。
- 快照里能看到当前模式。
- 单测覆盖：解析、缺省、重置保留、caps 优先于缺省、env 覆盖 caps。

## Notes

模式名避开 `SessionMode`。本票不做任何策略行为变化。

## Result

- IC 新增感知模式模块与会话字段；引擎接受声明，结束重置时保留模式；快照输出 `session.perception`。
- 编排服务读取 hello 的 `perception_mode` 与 `caps` 写法，环境变量覆盖并记录告警；就绪消息回显模式。
- 单元测试：IC 6 条、编排 6 条全绿；IC 全量 351 条通过。
