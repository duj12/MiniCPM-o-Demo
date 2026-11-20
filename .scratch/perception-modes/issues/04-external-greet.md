# 04 — 外部请求欢迎

Type: task
Status: resolved
Blocked by: 01, 02

## Goal

纯语音没有自动欢迎；由外部服务经编排服务请求一次欢迎，空闲时执行。

## Acceptance

- 编排服务提供会话级 HTTP 接口，接收可选身份 / 称呼 / 原因，转成 IC 的请求欢迎。
- 请求在无播报、用户未说话时立即执行；忙时排队；约 10 秒过期；返回 accepted / deferred / ignored。
- 只在纯语音可用；其他模式返回明确的「模式不支持」。
- 带称呼走 16 的熟人话术，否则走 15；事件带 `greet_source=external`。
- 执行后进入迎宾相位并记为已欢迎；纯语音不装配软退出，不会 10 秒后自行结束。
- 单测覆盖：空闲执行、忙时排队后执行、过期丢弃、错误模式拒绝、带/不带称呼话术。

## Notes

欢迎动作复用现有 15 / 16 / 17，不新增编号。

## Result

- IC：`Engine.request_greet(display_name=, identity_id=, reason=)`；空闲（IDLE/LISTENING、无播报、无 pending、用户没在说）下一拍执行，忙时排队，`external_greet_ttl_ms`（10s）过期丢弃。返回 `accepted` / `deferred` / `ignored`。
- 话术复用 15 / 16：带称呼走 16 的熟人话术，否则走 15；动作与播报事件带 `greet_source=external`，自动欢迎为 `auto`；快照 `session.greet_source` 可见。
- 执行后 `greet_spoken=True`、进入 GREETING；纯语音不装配软退出，不会 10 秒后自行 END。
- 其他模式：IC 直接返回 `ignored`；编排 `POST /v1/ic/greet` 返回 409 `mode_unsupported`，IC 不在线返回 503。
- 单测：IC 8 条（空闲带/不带称呼、忙时排队后执行、用户说话时排队、过期丢弃、其他模式拒绝、不软退、快照）；编排 4 条（模式闸、转发、旧 IC/未连接拒绝）。IC 全量 374 条通过。
- 提交：子模块 `24e26d9`，主仓（编排接口与指针）。
