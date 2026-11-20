# 07 — 回放与用例支持模式

Type: task
Status: resolved
Blocked by: 01

## Goal

同一段素材可以按不同模式回放：声明模式、抑制对应输入、按模式展开用例。

## Acceptance

- 回放工具增加模式参数；按模式抑制人脸 / 视觉输入，并在 hello 中声明模式。
- 用例清单每条支持「适用模式」字段，缺省完整版；运行器按声明展开。
- 评分器无需理解模式。
- 单测覆盖：参数解析、输入抑制、用例展开、缺省行为。

## Notes

矩阵只决定覆盖范围；空白模式不跑，不做反向断言。

## Result

- `orchestrator_replay.py`：新增 `--perception-mode {full,face_voice,voice_only}`（缺省 full）；模式写进 `session.start` 的 caps（`perception_mode:<mode>`），并决定抽帧：纯语音不抽任何人脸 / Omni 帧，人脸+语音不抽 Omni 帧。抽出 `build_parser()` / `hello_caps()` / `frame_plan()` 供单测。
- `test_data/tdd/run_suite.py`：用例可写 `modes`（缺省 `["full"]`），运行器按模式展开；非完整版的产物 id 加 `__<mode>` 后缀，避免覆盖；`x__voice_only` 可按单模式挑选。评分器不感知模式。
- 单测：`orchestrator/tests/test_replay_modes.py` 10 条（参数缺省/取值/非法、caps、输入抑制、用例缺省与展开、非法模式、产物 id）；`test_score.py` 22 条仍通过。
- 提交：`8e36798`。
