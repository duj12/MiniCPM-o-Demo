# 03 — 纯语音会话路径

Type: task
Status: open
Blocked by: 01, 02

## Goal

纯语音下会话能进入聆听、能回答、能被真打断，且不会因为没有人脸而 HOLD 或结束。

## Acceptance

- 首个主体语句（有转写或 VAD）在纯语音下进入聆听，不要求人脸。
- 纯语音下主体判定不要求口型：默认视为主体，由 `expects_reply` / `is_closing` 决定答不答、结不结束。
- 播报中真打断仍由 `barge_class` 触发 YIELD；附和与短句继续播。
- 没有够把握的 `barge_class` 票时，保留「压低音量、暂停、问判断服务是不是对着当前会话」的兜底。
- 单测覆盖：首句 ANSWER、附和不停播、真打断 YIELD、无票兜底、非主体 HOLD 分支不触发。

## Notes

不要新增转写词表。主体 fail-open 是已定决策。
