"""唇动切分门控：「多模态判定主说话人已停下」→ 让 ASR 段提前收尾。

编排层每收到一帧人脸观测（25Hz，``FaceObservation``）就喂进来一次；返回
``True`` 表示「现在该给 ASR 发 ``is_speaking=false``，把当前 VAD 段收尾」。
之后音频继续送，服务端从下一段重新识别。

## 为什么需要它

纯 VAD 断句只听「能量停了多久」。两种现场情况它必然错：

  · 用户说完一句、背景里另一个人（送货员/同事）马上接话：
    能量不断，VAD 把两句话合成一段 → 转写串话、turn_complete 打在错的地方；
  · 用户说完后笑了/环境有持续噪声：VAD 迟迟不关，turn_complete 要等很久。

8773（CAST-ASD，``speaking_contract=joint-v1``）给的是**主说话人**的
音视频联合结论：背景人说话、播报回声都不会让它 ``speaking=true``。

## 三场录制复盘出来的规则（probe_tools/lip/*.log，2026-12-01）

  · **武装**：本 ASR 段内必须先看到主说话人持续说话 ``arm_ms`` 才允许切。
    没有这道闸，「只有背景人说话」「人脸丢了」的段一开就会被切。
  · **触发**：武装后，主说话人连续 ``silence_ms`` 没说话（且该帧
    ``valid``）→ 切。
  · **不能再叠长确认窗**：8773 的 postproc 已有 ``hold_frames=3``（≈120ms）
    平滑，停顿只有 0.4~0.5s 时再多等 100ms 就会切进下一句话（实测 f712：
    7.9s 切是干净的，8.0s 就切进笑声、多出一个垃圾段）。
  · **valid=False 不算沉默**：扭头/出画/逆光时 ``speaking`` 也是 false，
    那不是「说完了」的证据，不推进静音计数。
  · 切一次后冷却 ``cooldown_ms``，并重新武装。
  · 只在 **ASR 段活跃**（收到过 ``2pass-online``、尚未收到 ``2pass-offline``）
    时工作：段已经关了还发 false，会得到一个空文本 final，把刚推出去的
    高置信快照清掉。

⚠️ 时间用**会话采样轴**（``FaceObservation.t``）而不是帧数：视频实际
帧率会在 12~25Hz 之间浮动（8773 单帧 80ms 时限流），按帧数算时长会漂。

## ⚠️ 2026-12-01 回放实测：结论本身随喂帧率变化

上面的规则和切点是在**逐帧（25Hz，每帧 40ms 音频）**下标定的。但真实
管线里 8773 只看到 **~10Hz** 的帧（``FaceWorker`` 的 ``in=566/processed=227``
—— 每帧一次 HTTP detect 要 80~110ms，跟不上 20~25fps 的输入），且每帧
携带 100~300ms 的音频。同一段 ``s-02bf67463f01``（目标句真实在 11.12s
停嘴、背景人 11.3s 接话）用探针按不同 stride 重放，8773 的 ``speaking``
在这三种有效帧率下的结束时刻：

  · 25.0Hz（40ms/帧）：11.12s
  · 12.5Hz（80ms/帧）：11.76s
  ·  8.3Hz（120ms/帧）：12.60s

即 **有效帧率越低，``speaking=false`` 到得越晚**（8773 内部按块/帧做
平滑，我们这边无法补偿）。10Hz 下晚 ~1s，切点已经落进背景人的话里，
所以 ``run_orch_agv.sh`` 默认 ``shadow``：先观察日志里的 ``t=``，等
有效帧率或服务端时延解决后，再 ``ORCH_LIP_CUT=apply``。
"""
from __future__ import annotations

import time
from typing import Optional

SR = 16000


class LipCutGate:
    """纯状态机（不碰网络、不碰日志），便于离线单测。"""

    def __init__(self, *, arm_ms: int = 240, silence_ms: int = 40,
                 cooldown_s: float = 0.8, sr: int = SR) -> None:
        self._arm_samples = max(0, int(arm_ms) * sr // 1000)
        self._silence_samples = max(0, int(silence_ms) * sr // 1000)
        self._cooldown_s = max(0.0, float(cooldown_s))
        self._active = False
        self._armed = False
        self._speak_t0: Optional[int] = None
        self._silent_t0: Optional[int] = None
        self._last_fire = float("-inf")

    # ------------------------------------------------------------------ #

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def active(self) -> bool:
        return self._active

    def segment_started(self) -> None:
        """ASR 段变为活跃（收到本段第一条 ``2pass-online``）。"""
        self._active = True
        self._armed = False
        self._speak_t0 = None
        self._silent_t0 = None

    def segment_closed(self) -> None:
        """ASR 段已收尾（``2pass-offline`` / ``is_final``）。"""
        self._active = False
        self._armed = False
        self._speak_t0 = None
        self._silent_t0 = None

    def step(self, t: int, valid: bool, speaking: bool,
             now: Optional[float] = None) -> bool:
        """喂一帧观测。返回 ``True`` = 现在该切。"""
        if not self._active:
            return False
        now = time.monotonic() if now is None else float(now)
        if now - self._last_fire < self._cooldown_s:
            return False
        if not valid:
            # 看不到脸：不把 speaking=false 当结论，也不推进静音计时
            return False
        t = int(t)
        if speaking:
            self._silent_t0 = None
            if self._speak_t0 is None:
                self._speak_t0 = t
            if (not self._armed
                    and t - self._speak_t0 >= self._arm_samples):
                self._armed = True
            return False
        # valid 且不说话
        self._speak_t0 = None
        if not self._armed:
            return False
        if self._silent_t0 is None:
            self._silent_t0 = t
            return self._silence_samples <= 0
        return t - self._silent_t0 >= self._silence_samples

    def fired(self, now: Optional[float] = None) -> None:
        """已经切了（或 shadow 记了一笔）：进冷却、重新武装。"""
        self._last_fire = (time.monotonic() if now is None else float(now))
        self._armed = False
        self._speak_t0 = None
        self._silent_t0 = None
