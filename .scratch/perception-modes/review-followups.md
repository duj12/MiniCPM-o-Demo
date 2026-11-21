# 感知模式 — 二次 code review 的未改项

来源：2026-11-21 对整改区间（主仓 `3413f86..HEAD`、子模块 `9b4848b..HEAD`）的
缩范围两轴 review。已修的五项见提交记录；下面这些是**明确记录、暂不修改**的
判断性项，避免下次 review 再当新发现。

## 记录不改

- **`_decode_video_frame` 名称**（`orchestrator/main.py`）：函数同时做「按模式
  丢弃并计数」和「base64 解码」。拆开或改名收益低，调用点只有两处。
- **默认模式字面量 `"full"`**：`resolve_perception_mode` 的兜底、回放参数默认值、
  `run_suite.DEFAULT_MODE` 各有一处。这是「什么都没声明时的产品默认值」，不是
  模式集合的重复定义；统一成一个常量会多一层间接，暂不处理。
- **`ORCH_STATE_HEAD=1` 时的能力声明**（`InteractionDownstream.describe()`）：
  非视觉模式下仍可能声明 `omni.state`。状态头本身不依赖 VLM 帧，当前无帧输入
  也不会产生状态；若将来状态头要按模式关闭，再单独收口。
- **非法 `ORCH_PERCEPTION_MODE` 静默忽略**：`normalize_perception_mode` 不认识
  时返回 None，随后按声明/默认走，不记日志。spec L75 只要求「覆盖时记日志」；
  非法值告警可以加，但需要决定是在 Settings 还是启动检查里报，留待下一个改动。
- **回放工具的两处验收修复**（`d767682` `f7380a1`）：属于测试工具，不在产品
  spec 范围内，但被 2026-11-20 的验收证明必要，保留。
- **外部欢迎的单一排队槽**：后一次请求覆盖前一次，不做队列。spec 只要求
  「忙时排队、约 10 秒过期」；调用方重复请求的语义由调用方负责。
- **`clear_session_on_end` 立即丢弃排队欢迎**：比 spec 的「约 10 秒过期」更严格。
  但 END 之后补播欢迎在产品上更糟，保留现状并在此记录。

## 已在本轮修掉（备查）

1. `greet_source` 只在 `external` 时清空；`auto` 保留（US27/US32）。
2. `orchestrator.config` 恢复为叶子模块：新增 `orchestrator/_vendor.py` 统一
   `sys.path` 引导；枚举在 `orchestrator.perception` 从来源导入、config 归一时
   延迟导入。新增测试断言 `import orchestrator.config` 不加载 `interaction.*`。
3. 三处同义反复测试改为行为断言（模式往返、回放参数接受、欢迎模式行为）。
4. `run_suite` 支持用例声明 `"greet": {...}`：仅 `voice_only` 在回放期间向
   `POST /v1/ic/greet` 请求一次，`accepted` 后停止。`v1-D15` 已声明三模式。
5. `advance_barge_hold` 查 `MOUTH_BARGE`；ANSWER 的视觉证据查 `ATTENTION`；
   各加一条 monkeypatch 规则表的测试。
