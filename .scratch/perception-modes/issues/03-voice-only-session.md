# 03 — 纯语音会话路径

Type: task
Status: resolved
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

## Result

- `engage_if_user_opened`：纯语音听到转写或 VAD 即进聆听，不再等人脸停稳；不绑脸轨。
- `speech_is_subject`：纯语音 fail-open（有转写或 VAD 即主体），不含任何词表；答不答、结不结束全交给 `expects_reply` / `is_closing`。
- `speaking_signal`：纯语音用 VAD ≥ MEDIUM，开口这一拍返回 LISTEN、听感修复让路，不再卡在 HOLD。
- 播报打断仍由 `barge_class` 决定；附和与短句继续播；无票时保留「压低 + 暂停 + 问『对着当前会话』」兜底。
- 单测：`tests/test_voice_only_session.py` 7 条（首句进聆听并 ANSWER、无脸主体 fail-open、开口 LISTEN、附和不停播、真打断 YIELD、无票兜底、同句不重复答）；IC 全量 366 条通过。
- 提交：子模块 `11c46cb`。
