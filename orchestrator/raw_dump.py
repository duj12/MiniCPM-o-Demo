"""原始视频转储 —— 边收边写盘，会话结束时 mux 成**单个**文件。

## 一场录制最后留下什么（2026-11-27 起）

成功收尾后留**三个**文件（其余是中间文件，自动删）：

* ``<prefix>-<sid>-raw.mkv`` —— 视频（``-c:v copy``，逐字节等于算法看到的帧）
  + **8 声道原始输入**（``-c:a copy``，单音轨）。这就是
  ``orchestrator_replay.py --video`` 直接能吃的那一份 —— 它从 mkv 里拿到的
  就是设备原始 8ch（ch2-5 当 mic、ch6-7 当 farend），重跑一遍真 AEC，
  与在线逐字节一致。
* ``<prefix>-<sid>-raw8.flac`` —— 与 mkv 音轨**同一份** 8 声道原始输入，
  单独成文件，方便直接抽通道/听/量电平（``ORCH_KEEP_RAW8=0`` 关掉，
  回到只留 mkv）。会话中流式写 ``.pcm``（不攒内存），收尾时转 FLAC
  （见 `pcm8_to_flac`）。删 flac 前**解码校验**采样数与录制时累计的一致。
* ``<prefix>-<sid>-aec.wav`` —— **AEC 之后**的单声道。它就是 ASR / Omni
  实际吃的音频（AEC 输出队列满时下游会丢段，但 wav 记录的是完整输出），
  排查"ASR 到底听到了什么"时直接播这一条（``ORCH_KEEP_AEC=0`` 关掉）。

没有 8ch 的会话（浏览器麦 / 客户端没送 ``pcm8_base64``）mkv 音轨退回
**AEC 后**的单声道用户语音（``ORCH_DUMP_MUX_AUDIO`` 仍可显式选 mic/aec）。

中间文件 ``-mic.wav`` / ``-raw.tsv`` / ``-raw.mjpeg`` 在 mux 成功后删除
（``ORCH_KEEP_WAV=1`` 可连 ``-aec.wav`` 一起全留；``ORCH_KEEP_RAW_MJPEG=1``
保留原始帧）。mic 不再单独留：8ch 的 ch2-5 均值能逐样本还原它。
``-face.mjpeg`` / ``-omni.mjpeg`` 默认**根本不写**（``ORCH_KEEP_FACE_MJPEG=1``
才写）—— 它们与 mkv 里的视频逐字节相同。

## 为什么要这个

``orchestrator_replay.py`` 只吃**一个**文件（``--audio`` / ``--video``），
再从它派生音频和两路抽帧。散装转储**不能**直接喂它。所以要想离线复现，
必须把「原始视频 + 音频」合成一个容器文件。

## 音轨用哪一路（``ORCH_DUMP_MUX_AUDIO``）

默认 **``auto``**：有 8ch 原始输入就用它（replay 全链路），否则按下面
``aec`` 的规则退回单声道。

``aec``：AEC 清洗后的**用户语音**。数字人播报从扬声器出来会被麦克风拾到
（实测回声比直达晚 ~400ms、包络相关 0.6），AEC 把它压掉约 40dB（TTS 段
逐段 ERLE 中位 39.8dB），所以这一路听感上"只有用户在说话"。

``mic``：AEC **之前**的原始麦克风，带回声。``orchestrator_replay.py``
重跑整条链路（含 AEC）时要用它 —— 拿 aec 轨去 replay 等于把回声消两遍。

没有 ``-aec.wav`` 时（浏览器原生 AEC / 未连算法 AEC）自动退回 ``mic``，
那一路上游已经被浏览器消过回声。

## 与「送给算法的帧」的关系（**本模块存在的核心前提**）

前端只抓**一路**帧（1280×720 q≈0.9），**同一份字节**同时用于：
    - 人脸检测   （``video_face``）
    - OmniLLM    （``video_omni``，同一个 tick 复用同一份字节）
    - 落盘录制   （本模块）

所以录下来的视频**逐字节等于**服务端喂给算法的视频 —— 不存在「录制一个
格式、算法用另一个格式」的偏差。复现时算法看到的就是当时看到的。

## 为什么要边收边写（不能像 face/omni 那样攒在内存里）

1280×720 q0.9 约 133KB/帧 × 10fps ≈ 1.3MB/s。攒 5 分钟就是 ~400MB 驻留。
``_dump_face`` / ``_dump_omni`` 那套 ``list.append`` 的做法在小帧上没问题，
在这个量级上不行。所以这里：**收到就追加写盘**，内存里只留一份
``(t_ms, nbytes)`` 的索引（每帧 2 个整数）。

## 时间轴

``t_ms`` 用与 face/omni 转储**完全相同**的表达式（``clock.now()*1000//SR``），
即「会话采样轴毫秒」—— 而 ``-mic.wav`` / ``-aec.wav``（两者逐采样对齐）
的第 0 个采样**就是** t=0。
两者同轴，这是音视频对齐的锚点。
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

#: 会话时间轴的 tick —— 25fps，与前端抓帧定时器一致。
#: ⚠️ 必须与前端 `VIDEO_TICK_MS` 保持同一个值：帧按真实时间戳落盘（见
#: tsv），tick 只是 mux 时把帧铺回等间隔网格用的。tick 比实际抓帧密
#: 不会出错（重复上一帧），比实际稀则会**丢帧**。
RAW_TICK_MS = 40

#: 写线程队列上限。满了**丢新帧**（不是丢旧帧）——
#: 录制要的是"完整到最后一刻"，丢最新的会丢掉会话结尾。
_QUEUE_MAX = 64

#: mux 成功后是否保留 `-raw.mjpeg`。
#:
#: 默认**删**：它是 ``-raw.mkv`` 视频轨的**逐字节前置**（``-c:v copy``），
#: 留着等于视频存两份、单场白占 740MB。设 `ORCH_KEEP_RAW_MJPEG=1` 可保留
#: —— 只在要做逐帧取证、且不信任容器封装时才有必要。
_KEEP_MJPEG = os.environ.get("ORCH_KEEP_RAW_MJPEG", "0") == "1"

#: mux 成功后是否保留**全部**中间 wav（``-mic.wav`` / ``-aec.wav``）与
#: ``-raw.tsv``。默认只保留 ``-aec.wav``（见 `_KEEP_AEC`），mic 和 tsv 删。
#: 设 ``ORCH_KEEP_WAV=1`` 可把 mic 也留下（逐样本对照 AEC 输入/输出）。
#: 没合成出 mkv 的会话（无摄像头 / 合成失败）无论如何都会保留它们。
_KEEP_WAV = os.environ.get("ORCH_KEEP_WAV", "0") == "1"

#: mux 成功后是否保留 ``-aec.wav``（**AEC 之后的单声道 = ASR/Omni 的输入**）。
#:
#: 默认**保留**：mkv 里是 8ch 原始输入，要听"消完回声的 ASR 输入"得单独
#: 混出来，而排查识别问题时最常问的就是它。``ORCH_KEEP_AEC=0`` 关掉。
_KEEP_AEC = os.environ.get("ORCH_KEEP_AEC", "1") == "1"

#: mux 成功后是否保留 ``-raw8.flac``（8 声道原始输入）。
#:
#: 默认**保留**：它与 mkv 音轨是同一份数据，但单独成文件才能直接抽通道/
#: 测电平（``ffplay -af "pan=mono|c0=c6"``）。``ORCH_KEEP_RAW8=0`` 关掉。
#: 删除前无论如何都会**解码校验**采样数与录制时累计的一致（见
#: `mux_raw_video`）；校验不通过则无论开关如何都保留 —— 唯一原始件不能
#: 因为"ffmpeg 说成功"就丢掉。
_KEEP_RAW8 = os.environ.get("ORCH_KEEP_RAW8", "1") == "1"

#: 复现文件（``-raw.mkv``）的音轨来源，见模块 docstring。
#:
#: * ``auto``（默认）—— 有 8ch 原始输入就用它，否则退回 ``aec``；
#: * ``aec`` —— AEC 清洗后的用户语音，不带数字人播报的回声；
#: * ``mic`` —— AEC 之前的原始麦克风，留给 ``orchestrator_replay.py``
#:   重跑整条链路（含 AEC）用。
_MUX_AUDIO_ENV = (os.environ.get("ORCH_DUMP_MUX_AUDIO") or "auto").strip().lower()
MUX_AUDIO = _MUX_AUDIO_ENV

#: 跳过原因是否要**说出来**。
#: 在线路径（会话收尾）静默 —— 无摄像头的会话本来就该安静跳过；
#: 离线补做（CLI）打开 —— 操作员需要知道缺的是哪个文件。
_VERBOSE_SKIP = False


class RawVideoWriter:
    """把原始帧追加写进 ``<prefix>-<sid>-raw.mjpeg`` + ``.tsv``。

    线程模型对齐 ``orchestrator/face/worker.py``：专用线程 + 有界队列，
    **绝不阻塞事件循环**（``offer`` 只做 ``put_nowait``）。

    为什么不是攒在内存里最后一次性写 —— 见模块 docstring（内存）。
    为什么帧一落地就 flush —— 每次 10 个小写，代价可忽略；换来的是
    **进程被杀也留下可用的 tsv**。
    """

    def __init__(self, prefix: str, sid: str):
        base = Path(prefix)
        self.mjpeg_path = Path(f"{base}-{sid}-raw.mjpeg")
        self.tsv_path = Path(f"{base}-{sid}-raw.tsv")
        self.prefix = prefix
        self.sid = sid
        #: 每帧 (t_ms, nbytes) —— mux 时据此切 mjpeg，不需要解析 JPEG
        self.index: List[Tuple[int, int]] = []
        self._q: "queue.Queue" = queue.Queue(maxsize=_QUEUE_MAX)
        self._thread: Optional[threading.Thread] = None
        self._fh = None
        self._tsv = None
        self.dropped = 0
        self.bytes_total = 0
        self._first_dims = ""

    def start(self) -> None:
        self.mjpeg_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.mjpeg_path, "wb")
        self._tsv = open(self.tsv_path, "w", encoding="utf-8")
        self._tsv.write("frame_index\tt_ms\tbytes\n")
        self._thread = threading.Thread(target=self._run, name="raw-dump",
                                        daemon=True)
        self._thread.start()
        logger.info("[%s] 原始视频转储开始：%s", self.sid, self.mjpeg_path)

    def offer(self, t_ms: int, jpeg: bytes) -> None:
        """入队一帧。**非阻塞** —— 队列满就丢这一帧并计数。

        ⚠️ 这里**不能**阻塞：调用方是 websocket 接收协程，堵住它等于
        把音频路径一起堵住（音频和视频在同一条接收循环里）。
        丢帧是可接受的 —— tsv 里留下时间空洞，mux 时用「保持上一帧」补上，
        对齐关系不破坏。
        """
        try:
            self._q.put_nowait((t_ms, jpeg))
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        i = 0
        while True:
            item = self._q.get()
            if item is None:
                break
            t_ms, jpeg = item
            try:
                if not self._first_dims:
                    self._first_dims = _jpeg_dims(jpeg) or ""
                self._fh.write(jpeg)
                self._tsv.write(f"{i}\t{t_ms}\t{len(jpeg)}\n")
                self._fh.flush()
                self._tsv.flush()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[%s] 原始帧写入失败：%s", self.sid, exc)
                break
            self.index.append((t_ms, len(jpeg)))
            self.bytes_total += len(jpeg)
            i += 1

    def stop(self, timeout: float = 5.0) -> None:
        """收尾：排空队列、关文件。**幂等**。"""
        if self._thread is None:
            return
        try:
            self._q.put_nowait(None)
        except queue.Full:
            # 队列满时哨兵进不去 —— 直接标记线程结束即可（遗留帧无所谓，
            # 会话都结束了，重要的是别把收尾卡住）
            pass
        self._thread.join(timeout=timeout)
        for fh in (self._fh, self._tsv):
            try:
                if fh:
                    fh.close()
            except OSError:
                pass
        self._thread = None
        logger.info("[%s] 原始视频转储 %s：%d 帧 / %.1fMB（丢 %d 帧）首帧尺寸=%s",
                    self.sid, self.mjpeg_path, len(self.index),
                    self.bytes_total / 1e6, self.dropped,
                    self._first_dims or "?")


def _jpeg_dims(b: bytes) -> Optional[str]:
    """从 JPEG 头读出 ``WxH``（只看 SOF 段）。读不出返回 None。

    用途：**尺寸中途变化会让 ``-c:v copy`` 产出坏流**（mjpeg 里混着两种
    分辨率）。mux 前用它逐帧校验，不一致就放弃 mux 并明确告警，而不是
    悄悄产出一个播不了的文件。
    """
    i = 2
    n = len(b)
    while i < n - 9:
        if b[i] != 0xFF:
            i += 1
            continue
        m = b[i + 1]
        # SOF0..SOF15（不含 DHT=0xC4 / JPG=0xC8 / DAC=0xCC）
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h = (b[i + 5] << 8) | b[i + 6]
            w = (b[i + 7] << 8) | b[i + 8]
            return f"{w}x{h}"
        if m in (0xD8, 0xD9) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        seg = (b[i + 2] << 8) | b[i + 3]
        i += 2 + seg
    return None


def _wav_duration_ms(path: Path) -> int:
    """读 wav 时长（毫秒）。失败返回 0。"""
    import wave
    try:
        with wave.open(str(path), "rb") as w:
            return int(w.getnframes() * 1000 / w.getframerate())
    except Exception:  # noqa: BLE001
        return 0


def _probe_audio(path: Path) -> Tuple[int, int]:
    """ffprobe 读第一条音轨：(声道数, 时长毫秒)。失败返回 ``(0, 0)``。

    为什么需要它：``_wav_duration_ms`` 用的是标准库 ``wave``，**读不了
    FLAC** —— 而 8ch 原始输入收尾时正是 FLAC。声道数还用来判断「这个
    flac 是不是真的 8 声道」（退化的文件别硬塞进 mkv）。
    """
    probe = shutil.which("ffprobe")
    if not probe:
        return 0, 0
    cmd = [probe, "-v", "error", "-select_streams", "a:0",
           "-show_entries", "stream=channels,duration", "-of", "json",
           str(path)]
    try:
        raw = subprocess.run(cmd, capture_output=True,
                             timeout=20).stdout.decode("utf-8", "replace")
        streams = json.loads(raw).get("streams") or []
    except Exception:  # noqa: BLE001
        return 0, 0
    if not streams:
        return 0, 0
    st = streams[0]
    try:
        ch = int(st.get("channels") or 0)
    except (TypeError, ValueError):
        ch = 0
    try:
        dur = float(st.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    return ch, int(dur * 1000)


def _count_decoded_samples(ffmpeg: str, path: Path, channels: int,
                           timeout_s: float = 300.0) -> int:
    """解码 mkv 的第一条音轨，返回**采样帧数**（``-1`` 表示失败）。

    用流式读取计数（不把整段音频读进内存：5 分钟 8ch s16le ≈ 150MB）。
    """
    fmt = {1: "s16le", 8: "s16le"}.get(channels, "s16le")
    cmd = [ffmpeg, "-v", "error", "-i", str(path),
           "-map", "0:a:0", "-f", fmt, "-ac", str(channels), "-"]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        return -1
    total = 0
    try:
        assert proc.stdout is not None
        while True:
            b = proc.stdout.read(1 << 20)
            if not b:
                break
            total += len(b)
        proc.wait(timeout=timeout_s)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        return -1
    if proc.returncode != 0:
        return -1
    return total // (2 * channels)


def _tick_indices(index: List[Tuple[int, int]], total_ms: int) -> List[int]:
    """把「按到达时间记录」的帧重采样到严格的 100ms tick 网格上。

    返回每个 tick 该用**第几帧**。帧在网格上「保持」到下一帧到来 ——
    于是：
      - 首帧之前的 ``[0, t_first)`` 自动保持第 0 帧（补上开场空隙）
      - 中途丢帧的空洞自动用上一帧填上，**不产生时间轴错位**
      - 每帧都仍是**收到过的原始字节**，没有任何重编码

    ⚠️ 为什么不用 ``-f concat``：实测它会把每段的 duration **量化到
    40ms 网格**（0.1s → 0.12s），而 ``-c:v copy`` + ``-framerate`` 的
    时长是精确的（3000 帧零漂移）。
    """
    if not index:
        return []
    end = max(total_ms, index[-1][0] + RAW_TICK_MS)
    n_ticks = int(math.ceil(end / RAW_TICK_MS))
    out: List[int] = []
    i = 0
    for k in range(n_ticks):
        t = k * RAW_TICK_MS
        while i + 1 < len(index) and index[i + 1][0] <= t:
            i += 1
        out.append(i)
    return out


def _feed_ffmpeg(cmd: List[str], mjpeg: Path,
                 index: List[Tuple[int, int]], ticks: List[int],
                 timeout_s: float) -> Tuple[bool, Optional["subprocess.Popen"],
                                            str]:
    """跑一次 ffmpeg 并按 tick 流式喂帧。返回 ``(成功?, 进程, 错误文本)``。

    抽出来是为了**可重试**（8ch copy 失败 → 重编码 → 去音轨），而每次
    尝试都要从头喂一遍帧；帧只从盘上读当前这一张，内存不涨。
    """
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE)
    except Exception as exc:  # noqa: BLE001
        return False, None, f"{type(exc).__name__}: {exc}"
    try:
        prev = -1
        cur = None
        with open(mjpeg, "rb") as fh:
            for k in ticks:
                while prev < k:
                    prev += 1
                    cur = fh.read(index[prev][1])
                    if len(cur) != index[prev][1]:
                        raise ValueError("mjpeg 提前结束")
                assert proc.stdin is not None
                proc.stdin.write(cur)
        # ⚠️ **必须用 `close()` + `wait()`，不能再调 `communicate()`**。
        #    `communicate()` 内部会再 flush 一次 stdin，而此时 stdin 已经
        #    关了 → `ValueError: flush of closed file`。实测踩过：ffmpeg
        #    其实**正常跑完了**，但这个异常让调用方以为失败，mkv 虽然写出来
        #    了却被当成没产出（异常还被 except 吞掉，只留一行 warning）。
        proc.stdin.close()
        proc.stdin = None
        err = proc.stderr.read() if proc.stderr else b""
        proc.wait(timeout=timeout_s)
        if proc.returncode != 0:
            return False, proc, (err or b"").decode("utf-8", "replace")[-500:]
    except Exception as exc:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        return False, proc, f"{type(exc).__name__}: {exc}"
    return True, proc, ""


def pcm8_to_flac(pcm_path: str, samples: int,
                 *, timeout_s: float = 900.0) -> Optional[str]:
    """``-raw8.pcm``（16k / s16le / 8ch 交错）→ ``-raw8.flac``，成功后删 pcm。

    会话中**流式写裸 PCM**（不攒内存，进程被杀也不丢），收尾时才压成 FLAC：
    无损、体积约 wav 的 50~70%，``soundfile``（replay 已用）直接能读。
    没有 ffmpeg 时保留 ``.pcm`` —— 它仍是完整可用的原始数据
    （``ffmpeg -f s16le -ar 16000 -ac 8 -i x.pcm out.wav`` 随时能转）。

    返回 flac 路径；失败/跳过返回 None（**永不抛异常**给收尾流程）。
    """
    src = Path(pcm_path)
    out = src.with_suffix(".flac")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        logger.warning("未找到 ffmpeg —— 8 声道保留裸 PCM：%s", src)
        return None
    cmd = [ffmpeg, "-y", "-loglevel", "error",
           "-f", "s16le", "-ar", "16000", "-ac", "8", "-i", str(src),
           "-c:a", "flac", str(out)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s)
    except Exception as exc:  # noqa: BLE001
        logger.warning("8 声道转 FLAC 失败（保留 pcm）：%s", exc)
        return None
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        logger.warning("8 声道转 FLAC 失败（保留 pcm）：%s",
                       (proc.stderr or b"")[-300:].decode("utf-8", "replace"))
        return None
    try:
        src.unlink()
    except OSError:
        pass
    logger.info("✅ 8 声道原始音频：%s（%.1fMB，%d 采样 = %.1fs）",
                out, out.stat().st_size / 1e6, samples, samples / 16000.0)
    return str(out)


def mux_raw_video(prefix: str, sid: str, *,
                  raw8: Optional[str] = None,
                  raw8_samples: int = 0,
                  timeout_s: float = 180.0) -> Optional[str]:
    """把 ``-raw.mjpeg`` + 音轨合成 ``-raw.mkv``。

    **视频 ``-c:v copy``**：帧字节与服务端收到的**一模一样**，绝不重编码
    （与 ``flush_video_dump`` 的同一条理由 —— 验证要用原始字节）。
    **音频 ``-c:a copy``**：音轨原样进容器，样本逐位不变。

    ⚠️ 音轨优先用 **8 声道原始输入**（``raw8``，默认探测
    ``<prefix>-<sid>-raw8.flac``）：replay 拿到它就能重跑真 AEC，与在线
    逐字节一致。没有 8ch 时才退回 ``-aec.wav``（AEC 后的用户语音，不带
    数字人播报的回声），再没有才 ``-mic.wav``；``ORCH_DUMP_MUX_AUDIO`` 仍可
    显式指定 mic/aec 覆盖这一优先级。

    ``raw8_samples``：录制时累计的 mic 采样数（= 8ch 的帧数）。给了它，
    合成后会**解码 mkv 校验采样数一致**再决定是否删除 flac —— 唯一原始件
    不能因为"ffmpeg 说成功"就丢。离线补做不传（校验从时长推不出来）。

    ⚠️ 容器必须是 **matroska(.mkv)**：mp4 **装不下 pcm_s16le**
    （``codec not currently supported in container``）。mkv 也已经在
    ``orchestrator_replay.py`` 的视频扩展名列表里，直接可喂。

    ⚠️ **不加 ``-shortest``**：它会在视频比音频短时**截断麦克风音频** ——
    而 replay 正是拿这段音频当"麦克风输入"的。
    ⚠️ **不加 ``-t``**：实测按块截断会引入尾部补零（32768 vs 32000 采样），
    完整拷贝则是逐样本精确的。

    返回生成的文件路径；跳过或失败返回 None（**永不抛异常**给调用方，
    收尾流程不该被它拖垮）。
    """
    mjpeg = Path(f"{prefix}-{sid}-raw.mjpeg")
    tsv = Path(f"{prefix}-{sid}-raw.tsv")
    mic = Path(f"{prefix}-{sid}-mic.wav")
    aec = Path(f"{prefix}-{sid}-aec.wav")
    raw8_path = Path(raw8) if raw8 else Path(f"{prefix}-{sid}-raw8.flac")
    out = Path(f"{prefix}-{sid}-raw.mkv")

    # ---- 8ch 原始输入优先（auto / 默认）----
    use_raw8: Optional[Path] = None
    raw8_ch, raw8_ms = 0, 0
    if MUX_AUDIO in ("auto", "raw8") and raw8_path.is_file():
        raw8_ch, raw8_ms = _probe_audio(raw8_path)
        if raw8_ch == 8:
            use_raw8 = raw8_path
        else:
            logger.warning("[%s] %s 不是 8 声道（ffprobe: %d）—— "
                           "音轨退回单声道", sid, raw8_path.name, raw8_ch)
    elif MUX_AUDIO not in ("auto", "raw8", "aec", "mic"):
        logger.warning("[%s] 未知的 ORCH_DUMP_MUX_AUDIO=%r —— 按 auto 处理",
                       sid, MUX_AUDIO)

    # ---- 单声道台轨（没有 8ch 时用）----
    # ⚠️ 两路都是 16k 单声道且**逐采样对齐**（实测用户语音段 0 延迟、
    #    相关 0.993），换轨不影响音视频对齐。
    if MUX_AUDIO == "mic":
        audio = mic
    else:
        audio = aec if aec.is_file() else mic
        if not aec.is_file():
            logger.info("[%s] 没有 -aec.wav（浏览器原生 AEC / 未连算法 AEC）"
                        "—— 音轨退回 -mic.wav（该路已被上游消过回声）", sid)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        logger.warning("[%s] 未找到 ffmpeg —— 跳过 mux（原始文件保留：%s）",
                       sid, mjpeg)
        return None
    if not mjpeg.is_file() or not tsv.is_file():
        # 没录到帧。**在线路径**上是正常的（无摄像头的会话就是这样），
        # 所以那里静默；但**离线补做**时操作员需要知道到底缺哪个文件，
        # 否则只看到一句"未生成"，无从下手。
        if _VERBOSE_SKIP:
            missing = [str(p) for p in (mjpeg, tsv) if not p.is_file()]
            logger.warning("[%s] 缺少原始转储文件，无法合成：%s",
                           sid, "、".join(missing))
            if not mjpeg.is_file():
                logger.warning("[%s] 注意：%s **不是**缺失，而是已被删除 —— "
                               "合成成功后会自动删它（视频已在 mkv 里）。"
                               "若 mkv 已存在，说明这场早已合成完成，无需补做。",
                               sid, mjpeg.name)
        return None
    if use_raw8 is None and not audio.is_file():
        logger.warning("[%s] 没有可用的音轨（raw8.flac / mic.wav / aec.wav "
                       "均缺失，未开音频转储？）—— 跳过 mux", sid)
        return None

    # 读索引（与写线程写出的 tsv 同源，但直接用文件保证与 mjpeg 一致）
    index: List[Tuple[int, int]] = []
    with open(tsv, "r", encoding="utf-8") as f:
        next(f, None)                                    # 表头
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 3:
                index.append((int(p[1]), int(p[2])))
    if len(index) < 2:
        logger.warning("[%s] 原始视频帧太少（%d 帧）—— 跳过 mux",
                       sid, len(index))
        return None

    # 逐帧校验尺寸一致（混尺寸会让 -c:v copy 产出坏流）
    dims = None
    with open(mjpeg, "rb") as fh:
        for _, n in index:
            b = fh.read(n)
            if len(b) != n:
                logger.warning("[%s] mjpeg 长度与 tsv 不符 —— 跳过 mux", sid)
                return None
            d = _jpeg_dims(b)
            if dims is None:
                dims = d
            elif d != dims:
                logger.warning("[%s] ⚠️ 原始帧尺寸中途变化（%s → %s）—— "
                               "跳过 mux，避免产出坏流。原始文件保留：%s",
                               sid, dims, d, mjpeg)
                return None

    if use_raw8 is not None:
        # 时长优先用**录制时累计的采样数**（精确）；离线补做没有它时退回
        # ffprobe 时长（够用：tick 网格只需覆盖到音频末尾）。
        audio_ms = (int(raw8_samples * 1000 // 16000) if raw8_samples
                    else raw8_ms)
        audio_name = use_raw8.name
    else:
        audio_ms = _wav_duration_ms(audio)
        if not audio_ms:
            audio_ms = _probe_audio(audio)[1]
        audio_name = audio.name
    ticks = _tick_indices(index, audio_ms)
    if not ticks:
        return None

    fps = 1000.0 / RAW_TICK_MS
    logger.info("[%s] 正在合成复现文件：%d 帧 / 音频 %.1fs（%s%s）→ %s",
                sid, len(ticks), audio_ms / 1000.0, audio_name,
                "，8ch" if use_raw8 is not None else "", out.name)
    # ⚠️ 8ch FLAC 在 mkv 里是**单条音轨**；ffmpeg `-c:a copy` 直接拷。
    #    万一某个构建不支持（或 flac 编码参数怪），依次退回：
    #    重编码 flac → 去掉音轨（至少留可播的视频）。
    if use_raw8 is not None:
        attempts = [
            (use_raw8, ["-c:a", "copy", "-metadata:s:a:0", "title=raw8"]),
            (use_raw8, ["-c:a", "flac", "-metadata:s:a:0", "title=raw8"]),
            (None, []),
        ]
    else:
        attempts = [(audio, ["-c:a", "copy"])]
    proc = None
    audio_included = False
    for k, (a_in, a_codec) in enumerate(attempts, 1):
        cmd = [ffmpeg, "-y", "-loglevel", "error",
               "-thread_queue_size", "512",
               "-f", "image2pipe", "-framerate", (f"{fps:g}"),
               "-vcodec", "mjpeg", "-i", "pipe:0"]
        if a_in is not None:
            cmd += ["-i", str(a_in)]
        cmd += ["-map", "0:v", "-c:v", "copy"]
        if a_in is not None:
            cmd += ["-map", "1:a"] + a_codec
        cmd += ["-f", "matroska", str(out)]
        ok, _proc, _err = _feed_ffmpeg(cmd, mjpeg, index, ticks, timeout_s)
        if ok:
            proc = _proc
            audio_included = a_in is not None
            if k > 1:
                logger.warning("[%s] mux 第 %d 次尝试成功（%s）", sid, k,
                               "无音轨" if a_in is None else "重编码音频")
            break
        if k == len(attempts):
            logger.warning("[%s] 合成失败：%s", sid, _err)
            return None
        logger.warning("[%s] mux 第 %d 次尝试失败（%s）：%s —— 换方式重试",
                       sid, k, "copy" if k == 1 else "flac", _err[-200:])
    if proc is None:
        return None

    # 成功判据用**文件真的在且非空**，不只信 returncode —— 多一道保险，
    # 免得再出现"其实写出来了却报失败"的反向情况
    if not out.is_file() or out.stat().st_size == 0:
        logger.warning("[%s] 合成后文件不存在或为空：%s", sid, out)
        return None

    # ---- 删 flac 之前先校验：mkv 里的音轨采样数必须与录制时累计的一致 ----
    # 唯一原始件不能因为"ffmpeg 说成功"就丢掉。只在线路径有精确的
    # ``raw8_samples``；离线补做从时长推不出精确帧数，跳过校验（且不删）。
    raw8_verified = False
    if use_raw8 is not None:
        if raw8_samples:
            got = _count_decoded_samples(ffmpeg, out, 8)
            if got == raw8_samples:
                raw8_verified = True
            else:
                logger.warning(
                    "[%s] ⚠️ mkv 音轨采样数校验不符（解码 %d / 录制 %d）"
                    "—— 保留 %s 不删", sid, got, raw8_samples,
                    use_raw8.name)
        if raw8_verified and not _KEEP_RAW8:
            try:
                mb = use_raw8.stat().st_size / 1e6
                use_raw8.unlink()
                logger.info("[%s] 已删除 %s（8ch 已在 mkv 音轨里，省 %.0fMB）",
                            sid, use_raw8.name, mb)
            except OSError as exc:
                logger.warning("[%s] 删除 %s 失败：%s", sid, use_raw8.name, exc)
        elif raw8_verified:
            logger.info("[%s] 保留 %s 作独立音轨（%.0fMB，校验通过；"
                        "ORCH_KEEP_RAW8=0 可关）", sid, use_raw8.name,
                        use_raw8.stat().st_size / 1e6)
        elif not raw8_samples:
            logger.info("[%s] 离线补做：保留 %s（采样数无法精确校验）",
                        sid, use_raw8.name)

    # ⚠️ **mjpeg 是 mkv 的逐字节前置**（``-c:v copy``，见本模块 docstring）。
    #    合成成功后它就是冗余的，删掉只留 mkv。
    if not _KEEP_MJPEG:
        try:
            # 先取大小再删 —— 删完再 stat 会 FileNotFoundError
            mb = mjpeg.stat().st_size / 1e6 if mjpeg.is_file() else 0.0
            mjpeg.unlink()
            logger.info("[%s] 已删除 -raw.mjpeg（视频已在 mkv 里，省 %.0fMB）",
                        sid, mb)
        except OSError as exc:
            logger.warning("[%s] 删除 -raw.mjpeg 失败：%s", sid, exc)
    # 中间文件：音轨真的进了容器才删。若最后退化到「无音轨」那次尝试，
    # 这些 wav 就是唯一的音频 —— **绝不能删**。
    #
    # 默认保留 `-aec.wav`（= ASR/Omni 吃的音频）和 `-raw8.flac`（8ch 原始，
    # 见 `_KEEP_RAW8`）—— 它们是最常被单独回放/测量的两条轨。mic 仍删：
    # 8ch 的 ch2-5 均值能逐样本还原它；tsv 是 mkv 的帧索引，一并删。
    if audio_included:
        if _KEEP_WAV:
            keep = {mic, aec, tsv}
        else:
            keep = {aec} if _KEEP_AEC else set()
        for p in (mic, aec, tsv):
            if p in keep:
                continue
            try:
                if p.is_file():
                    p.unlink()
            except OSError as exc:
                logger.warning("[%s] 删除中间文件 %s 失败：%s", sid, p, exc)
        kept = [p.name for p in (mic, aec, tsv) if p in keep and p.is_file()]
        if kept:
            logger.info("[%s] 单独保留音频轨：%s", sid, "、".join(kept))
    elif not audio_included:
        logger.warning("[%s] ⚠️ mkv 没有音轨 —— 保留 mic/aec/tsv 原始件", sid)
    logger.info("[%s] ✅ 复现文件已生成：%s（%.1fMB，video=copy audio=%s，"
                "尺寸=%s，%d 帧）。复现：python orchestrator_replay.py "
                "--video %s --face-fps %d --omni-fps 1",
                sid, out, out.stat().st_size / 1e6,
                "copy" if audio_included else "none",
                dims, len(ticks), out,
                int(round(1000.0 / RAW_TICK_MS)))
    return str(out)


# ====================================================================== #
#  离线补做 mux
# ======================================================================

def _main(argv: Optional[List[str]] = None) -> int:
    """命令行：给**已有的**转储补做 mux。

    为什么需要它 —— 会话收尾**不保证**跑得到 mux 那一步：
        `_shutdown_session` 在 drain 超时后会 `await asyncio.gather(*tasks)`，
        若某个被取消的后台任务不响应取消，收尾协程就**永远等下去**，
        `close()` 根本不会执行（实测踩过：会话 `7495df3d4ead` 卡在这里，
        `close()` 一行日志都没有）。
    **好消息是数据没丢**：`RawVideoWriter` 每帧都 flush 到盘，所以
    `.mjpeg` + `.tsv` 是完整的、可用的 —— 只是少了 mux 这一步。
    这条命令就是用来补那一步的。

    用法：
        python -m orchestrator.raw_dump <prefix> <sid>
        python -m orchestrator.raw_dump /path/orchdump/s s-7495df3d4ead

    完成后与自动路径**行为一致**（含删除重复的 `-raw.mjpeg`）。
    """
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m orchestrator.raw_dump",
        description="给已有的原始转储补做 mux（会话收尾卡住时的补救）")
    ap.add_argument("prefix", help="转储路径前缀，如 /path/orchdump/s")
    ap.add_argument("sid", help="会话 id（文件名的 <sid> 段）")
    ap.add_argument("--keep-mjpeg", action="store_true",
                    help="保留 -raw.mjpeg（默认合成成功后删除）")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(message)s")
    global _KEEP_MJPEG, _VERBOSE_SKIP
    if args.keep_mjpeg:
        _KEEP_MJPEG = True
    _VERBOSE_SKIP = True          # 离线时把跳过原因说清楚
    r = mux_raw_video(args.prefix, args.sid)
    if r is None:
        print("未生成 mkv —— 原因见上方告警。原始文件不会被破坏，可反复重试。")
        return 1
    print(f"完成：{r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
