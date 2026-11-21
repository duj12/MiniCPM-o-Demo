# 08 — 代表 clip 与 ADD01 验收

Type: task
Status: resolved
Blocked by: 02, 03, 04, 07

## Goal

用少量代表 clip 验证接线，并让 ADD01 在完整版与人脸+语音下各有通过证据。

## Acceptance

- 每种模式、每类 SOP 家族各 1–2 条代表 clip 跑通。
- 纯语音：首句回答、真打断、附和继续播、外部欢迎各一条。
- 人脸+语音：欢迎、离场结束、无注意力暂停、ADD01 各一条。
- ADD01 现有两条 11/7 素材是 badcase；修到通过或补录，并记录结论。
- 完整版回归：现有 TDD 汇总不退化。

## Notes

若 ADD01 不绿，先定位是感知输入（唇动 / 主体）还是策略问题，不用词表绕过。

## Result

- 用例清单 `test_data/tdd/cases.json` 给代表 clip 标了适用模式：`v1-D15` 为三种模式（纯语音靠用例声明的外部欢迎），`v1-D24` / `supp-09` / `supp-279` 为 `full + face_voice`，`v1-A07` / `v2-03-1` 为 `full + voice_only`；其余保持缺省完整版。评分器仍不理解模式。
- **完整版回归 54/54 PASS**（v2 30、v1_new 21、supplement 3）。整改后复跑：首轮 51 条直接过，`v2-05-1`（注意力暂停时序）、`v2-10-2`（只收到 1 次 ANSWER）、`v1-A39`（未出结束语）各重跑一次即 PASS —— 与上一版 spec 记录过的 ASR/尾句/时序抖动同类，不是本次改动引入。
- **人脸+语音**：`v1-D15` GREET；`v1-D24` END；`supp-09` 两次介绍 ANSWER（11700 / 22900ms）+ 二次介绍前 YIELD（20700ms）+ 旁白不答；`supp-279` 单次介绍 ANSWER（9700ms）+ 旁白不答。四条 exit 0 / PASS。
- **人脸+语音无注意力暂停**：`v2-05-1` 在 face_voice 下 ANSWER 天气（8000ms），回放日志 0 条 `tts.pause`/`tts.resume`；同一素材完整版是 pause 3.95s → resume。该断言依赖 VLM 的 attention 文本，而 face_voice 按设计没有 VLM，写进自动模式矩阵只会要求一次不该发生的暂停，因此 `v2-05-1` 只声明完整版。
- **纯语音**：`v1-A07` 首句 ANSWER（9300ms）+ 真打断 YIELD（19800ms）；`v2-03-1` ANSWER AIGC（11400ms）且附和处不 YIELD；`v1-D15` 声明三模式并带 `"greet": {"display_name": "小王"}`，`run_suite` 在 `voice_only` 下回放期间请求 `POST /v1/ic/greet`（`accepted`，`perception_mode=voice_only`）→ 单次 GREET，exit 0。外部欢迎因此可复现，不再依赖手工脚本。纯语音不自动欢迎、没有离场 END，D18 这类靠人脸触发的欢迎素材不计入纯语音矩阵。
- **ADD01 结论**：现有两条 11/7 素材（`supp-279`、`supp-09`）在完整版与人脸+语音下都已通过，无需补录。此前的 badcase 修在感知/策略路径（StartLux 的内容探针、主体归属与模式门控），没有新增任何转写词表；`_ATTENTION_AWAY_TOKENS` 未扩展，backchannel 启发式未动。
- 验收暴露并修掉的工具问题：未设 `ORCH_PERCEPTION_MODE` 时默认值 `full` 被当成运维覆盖，客户端声明的模式全部失效（`3413f86`）；服务端 drain 完先断时回放误记 exit 1（`d767682`）；本地影子服务需要用明文 ws（`run_suite` 新增 `ORCH_REPLAY_WS=1`，`f7380a1`）。
- 产物：整改后的完整版与各模式回放、评分记录在 `/tmp/tdd_modes/regression3/`（`summary.jsonl`、`progress.txt`、各 `*.replay.log`）；`v1-D15` 三种模式分别 GREET @2100 / @2200 / @13900ms（纯语音那次由用例声明的外部请求触发）。
- 二次缩范围 review（主仓 `3413f86..HEAD`、子模块 `9b4848b..HEAD`）后的五项整改：`greet_source` 只在外部来源时清、`orchestrator.config` 恢复叶子模块（统一 `_vendor` 引导）、同义反复测试改为行为断言、外部欢迎可由用例声明复现、抢话累计与 ANSWER 视觉证据改为查规则表。未改项记录在 `.scratch/perception-modes/review-followups.md`。
