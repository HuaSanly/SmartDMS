"""单轮对话。采集和推理在独立线程中运行，复用 VoiceManager 的合成与播放队列。"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import Future
from uuid import uuid4

from utils import get_logger

from ..reply_speech import mac_reply_wav, styled_reply_tts
from ..driver_questions import normalize_voice_question
from ..reply_tone import self_reported_emotion
from .asr import StreamingASR
from .config import DialogueConfig
from .emotion import infer_emotion, load_model
from .llm_bridge import LLMBridge
from .microphone import Microphone
from .vad import SpeechEndpoint
from .wake_word import WakeWordDetector, check_words

logger = get_logger(__name__)


class DialogueManager:
    """与播放线程共享短时状态锁。所有耗时操作及外部接口调用均在锁外执行。"""

    def __init__(self, voice, config=None):
        self.voice = voice
        self.lock = voice._cv
        self.cfg = DialogueConfig(**(config or {}))
        self.words = check_words(self.cfg.wake_words)
        self.device = self.cfg.microphone
        self.bridge: LLMBridge | None = None
        self.audio_observer = None
        self.reply_backend = None
        self._emotion_inflight = None
        self.user = None
        self.danger = self.playing = False
        self.resume_at = 0.0
        self._thread = None
        self._stop = threading.Event()
        self._stopped = Future()
        self._stopped.set_result(None)
        self.cancelled = threading.Event()
        self.data = {"state": "STOPPED", "last_error": None}
        self._clear_text()

    def _clear_text(self):
        self.data.update(keyword=None, partial_text="", final_text="", reply_text="", request_id=None,
                         asr_source=None, wake_at=None, transcription_sec=None, emotion=None, reply_tone=None)

    def status(self):
        with self.lock:
            return {**self.data, "wake_words": list(self.words), "microphone": self.device,
                    "bridge_bound": self.bridge is not None, "danger": self.danger}

    def start(self) -> Future:
        with self.lock:
            if not self.cfg.enabled or self.voice._closed.is_set():
                raise RuntimeError("语音对话未启用或管理器已关闭")
            if self._thread is not None:
                if self._stop.is_set():
                    raise RuntimeError("请等待上一次语音对话停止")
                return self._ready
            self._stop.clear()
            self._ready, self._stopped = Future(), Future()
            # 任务生命周期由 stop 控制，不允许调用方取消 Future 后仍打开设备。
            self._ready.set_running_or_notify_cancel()
            self._stopped.set_running_or_notify_cancel()
            self._clear_text()
            self.data.update(state="STARTING", last_error=None)
            self._thread = threading.Thread(target=self._run, name="dms-dialogue", daemon=True)
            self._thread.start()
            return self._ready

    def stop(self) -> Future:
        with self.lock:
            self._stop.set()
            self.cancel()
            return self._stopped

    def close(self):
        with self.lock:
            thread = self._thread
            self.stop()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3)
            if thread.is_alive():
                logger.warning("语音对话线程仍在退出，请检查外部接口是否阻塞")

    def cancel(self, *, active_only=False):
        with self.lock:
            self._clear_text()
            # Revoking consent while idle must not discard the next local wake word.
            if active_only and self.data["state"] == "IDLE":
                return
            self.cancelled.set()
            if self._thread is not None:
                self.data["state"] = "STOPPING" if self._stop.is_set() else "RESETTING"

    def set_bridge(self, bridge: LLMBridge | None):
        if bridge is not None and not all(callable(getattr(bridge, name, None)) for name in
                                          ("submit_text", "poll_reply", "cancel_request")):
            raise TypeError("LLM 接口需要 submit_text、poll_reply、cancel_request")
        with self.lock:
            if self.bridge is bridge:
                return
            # 空闲时只换接收方，不清空麦克风里刚到的唤醒音频。
            if self.data["state"] not in ("IDLE", "STOPPED"):
                self.cancel()
            self.bridge = bridge

    def set_words(self, words):
        words = check_words(words)
        with self.lock:
            if self.words != words:
                self.cancel()
                self.words = words

    def select_device(self, device):
        if device is not None and (type(device) is not int or device < 0):
            raise ValueError("麦克风编号应为非负整数或 None")
        with self.lock:
            if self.device != device:
                self.cancel()
                self.device = device

    # 以下三个通知由 VoiceManager 持锁调用，只更新内存状态。
    def sync(self, danger, user):
        if (danger and not self.danger) or self.user != user:
            self.cancel()
        self.user, self.danger = user, danger

    def output_started(self):
        self.playing = True
        if self.data["state"] in ("IDLE", "LISTENING", "ANALYZING"):
            self.cancel()

    def output_finished(self):
        self.playing = False
        self.resume_at = time.monotonic() + self.cfg.echo_guard_sec

    def muted(self):
        return self.danger or self.playing or time.monotonic() < self.resume_at

    def _run(self):
        loop = _Loop(self)
        ready, stopped = self._ready, self._stopped
        failure = None
        try:
            loop.run(ready)
        except Exception as exc:
            failure = exc
            logger.exception("语音对话已停止，保留驾驶风险判断和本地提醒")
        finally:
            loop.cleanup()
            with self.lock:
                self._thread = None
                if failure is not None:
                    self.data.update(state="ERROR", last_error=str(failure))
                else:
                    self.data["state"] = "STOPPED"
            if not ready.done():
                ready.set_exception(failure or RuntimeError("对话启动已取消"))
            stopped.set_result(None)


class _Loop:
    """仅对话线程拥有模型流、采集设备和未完成的请求。"""

    def __init__(self, manager):
        self.m = manager
        self.cfg = manager.cfg
        self.mic = self.asr = self.kws = None
        self.words = self.device = None
        self.bridge = self.pending = self.tts = None
        self.transcription = None
        self.emotion_model = self.emotion_task = None
        self.capture_emotion = False
        self.waiting_text = None
        self.endpoint = None
        self.fallback_blocks = None
        self.blocks = []
        self.cancelled = manager.cancelled
        self.state = "STARTING"
        self.follow_up = False

    def _publish(self, state, **fields):
        self.state = state
        with self.m.lock:
            if not self.cancelled.is_set():
                self.m.data.update(state=state, **fields)

    def _cancel_pending(self):
        self.blocks.clear()
        self.waiting_text = None
        if self.emotion_task is not None:
            self.emotion_task.cancel()
            self.emotion_task = None
        self.fallback_blocks = None
        self.endpoint = None
        if self.transcription is not None:
            self.transcription.cancel()
            self.transcription = None
        if self.pending is not None:
            request_id, self.pending = self.pending, None
            try:
                self.bridge.cancel_request(request_id)
            except Exception:
                logger.warning("外部对话请求取消失败，已忽略后续回复")

    def cleanup(self):
        self.cancelled.set()
        self._cancel_pending()
        if self.mic is not None:
            try:
                self.mic.close()
            except Exception:
                logger.exception("关闭麦克风失败")

    def _reset(self, error=None, *, follow_up=False):
        self.cancelled.set()
        self.follow_up = follow_up
        self._cancel_pending()
        self.tts = None
        m = self.m
        with m.lock:
            self.cancelled = m.cancelled = threading.Event()
            words, device = m.words, m.device
        if self.kws is None or self.words != words:
            self.kws = WakeWordDetector(self.cfg, words)
            self.words = words
        else:
            self.kws.reset()
        if self.mic is None or self.device != device:
            if self.mic is not None:
                self.mic.close()
                self.mic = None
            if m._stop.is_set():
                return
            self.mic = Microphone(self.cfg, device)
            self.device = device
        with m.lock:
            muted = m.muted()
        self.mic.listen(not muted)
        self._publish("PAUSED" if muted or follow_up else "IDLE", last_error=error, partial_text="", request_id=None)

    def run(self, ready):
        if self.cfg.emotion_enabled:
            self.emotion_model = self.m.voice._work.submit(load_model, self.cfg.emotion_dir)
        if not self.cfg.cloud_vad:
            self.asr = StreamingASR(self.cfg)
        self._reset()
        if self.m._stop.is_set():
            return
        ready.set_result(True)
        while not self.m._stop.is_set():
            if self.cancelled.is_set():
                self._reset()
                continue
            if self.state == "PAUSED":
                with self.m.lock:
                    muted = self.m.muted()
                if not muted:
                    self.mic.listen(True)
                    if self.follow_up:
                        self._begin_question(None)
                    else:
                        self._publish("IDLE")
            elif self.state in ("IDLE", "LISTENING"):
                try:
                    self._read()
                except BufferError:
                    self._reset("audio_overflow")
                continue
            elif self.state == "TRANSCRIBING":
                self._transcribed()
            elif self.state == "ANALYZING":
                self._finish_emotion()
            elif self.state == "WAITING_LLM":
                self._poll()
            elif self.state == "SYNTHESIZING":
                self._synthesizing()
            elif self.state == "SPEAKING":
                self._speaking()
            self.cancelled.wait(min(0.02, self.cfg.poll_sec))

    def _begin_question(self, keyword):
        self.follow_up = False
        self.wake_keyword = keyword or ""
        self.retried_wake_tail = False
        self.started_at = time.monotonic()
        self.deadline = self.started_at + self.cfg.speech_timeout_sec
        with self.m.lock:
            self.bridge, self.user = self.m.bridge, self.m.user
            self._publish("LISTENING", keyword=keyword, partial_text="", final_text="", reply_text="",
                          last_error=None, asr_source=None, wake_at=self.started_at, transcription_sec=None,
                          emotion=None, reply_tone=None)
        prepare = getattr(self.bridge, "transcription_for", None)
        self.schedule = prepare(self.user, self.cancelled) if prepare else None
        self.wake_silence = None
        if keyword and getattr(self.bridge, "reply_to_wake", False) and self.mic.rate in (8000, 16000, 32000, 48000):
            self.wake_silence = SpeechEndpoint(self.cfg, self.mic.rate)
        model = self.emotion_model
        # A running native inference cannot be interrupted by Future.cancel().
        # Skip this turn instead of queuing more audio behind a late result.
        previous = self.m._emotion_inflight
        self.capture_emotion = (model is not None and (previous is None or previous.done())
                                and (not model.done() or model.result() is not None))
        if self.cfg.cloud_vad and self.schedule and self.mic.rate in (8000, 16000, 32000, 48000):
            self.endpoint = SpeechEndpoint(self.cfg, self.mic.rate)
        else:
            self.endpoint = None
            self._start_local()

    def _read(self):
        # 播放可能恰好在恢复采集与发布 IDLE 之间启动，读取前再检查一次。
        with self.m.lock:
            if self.m.muted():
                self.cancelled.set()
                return
        audio = self.mic.read()
        if self.cancelled.is_set():
            return
        if audio is None:
            if self.state == "LISTENING" and time.monotonic() >= self.deadline:
                self._reset("speech_timeout")
            return
        if self.state == "IDLE":
            hit = self.kws.accept(audio, self.mic.rate)
            if not hit:
                return
            keyword, audio = hit
            self._begin_question(keyword)
            if self.endpoint is not None:
                # Keep the keyword detector's buffered tail for uninterrupted speech,
                # but only count fresh microphone frames towards the endpoint.
                if len(audio):
                    self.blocks.append(audio.copy())
                return
            if not len(audio):
                return
        if self.schedule is not None or self.capture_emotion:
            self.blocks.append(audio.copy())
        if self.endpoint is not None:
            result = self.endpoint.accept(audio)
            if result == "complete":
                self._finish_audio(None)
            elif result == "timeout":
                self._reset("speech_timeout")
            return
        text, endpoint = self.asr.accept(audio, self.mic.rate)
        if self.m.audio_observer is not None:
            self.m.audio_observer(audio, self.mic.rate)
        tail = text.strip(" 。！？,.!?")
        if self.wake_keyword and getattr(self.bridge, "reply_to_wake", False):
            greeting = tail in ("", self.wake_keyword, "小安", "我小安")
            if self.wake_silence is not None and greeting:
                self.wake_silence.accept(audio)
                # A blank ASR result can also mean that the question is still being spoken.
                if self.wake_silence.frames >= 125 and self.wake_silence.quiet >= self.wake_silence.silence_frames:
                    endpoint = True
            if endpoint and greeting:
                self._finish_audio(self.wake_keyword)
                return
        # A short pause after the keyword can terminate ASR on the keyword's
        # trailing syllables. Allow one restart within the original silence budget.
        if (endpoint and not self.retried_wake_tail
                and time.monotonic() < self.started_at + self.cfg.speech_timeout_sec
                and (tail == self.wake_keyword or
                     (self.wake_keyword.endswith("小安") and tail in ("小安", "我小安")))):
            self.retried_wake_tail = True
            self.blocks.clear()
            self.asr.start()
            self.deadline = self.started_at + self.cfg.speech_timeout_sec
            self._publish("LISTENING", partial_text="")
            return
        if text:
            # 只在等待首句时使用 5 秒超时。设备采集间隙不能截断更长的有效发言。
            self.deadline = self.started_at + self.cfg.max_speech_sec + self.cfg.silence_sec
        self._publish("LISTENING", partial_text=text)
        if not endpoint or self.cancelled.is_set():
            return
        if not text:
            self._reset("speech_timeout")
            return
        self._finish_audio(text)

    def _start_local(self):
        if self.asr is None:
            self.asr = StreamingASR(self.cfg)
        self.asr.start()

    def _finish_audio(self, text):
        if self.cancelled.is_set():
            return
        self.mic.listen(False)
        if (self.capture_emotion and self.emotion_model.done() and self.blocks
                and not (text and self_reported_emotion(text))):
            model = self.emotion_model.result()
            if model is not None:
                self.emotion_task = self.m.voice._work.submit(
                    infer_emotion, model, tuple(self.blocks), self.mic.rate)
                self.m._emotion_inflight = self.emotion_task
        if self.schedule is not None:
            self.transcription = self.schedule(self.blocks, self.mic.rate)
            if text is None:
                self.fallback_blocks = self.blocks
            self.blocks = []
            if self.transcription is not None:
                self.local_text = text
                self.transcription_start = time.monotonic()
                self._publish("TRANSCRIBING", partial_text="")
                return
        self.blocks.clear()
        if text is None:
            self._reset("transcription_cancelled")
        else:
            self._submit(text, "local")

    def _transcribed(self):
        if not self.transcription.done():
            return
        try:
            text = self.transcription.result()
        except Exception:
            logger.warning("云端语音识别失败，使用本地识别结果")
            text = None
        self.transcription = None
        blocks, self.fallback_blocks = self.fallback_blocks, None
        if self.cancelled.is_set():
            return
        self._publish("TRANSCRIBING", transcription_sec=round(time.monotonic() - self.transcription_start, 3))
        if text:
            self._submit(normalize_voice_question(text), "deepseek")
        else:
            fallback = self.local_text
            if blocks is not None:
                self._start_local()
                for block in blocks:
                    if self.cancelled.is_set():
                        return
                    fallback, _ = self.asr.accept(block, self.mic.rate)
            if fallback:
                self._submit(fallback, "local_fallback")
            else:
                self._reset("speech_timeout")

    def _submit(self, text, source):
        if self.cancelled.is_set():
            return
        emotion = self_reported_emotion(text)
        if self.emotion_task is not None and emotion is None:
            self.waiting_text = (text, source)
            self.deadline = time.monotonic() + self.cfg.emotion_timeout_sec
            self._publish("ANALYZING", final_text=text, partial_text="", asr_source=source)
            self._finish_emotion()
            return
        if self.emotion_task is not None:
            self.emotion_task.cancel()
            self.emotion_task = None
        self._send_text(text, source, emotion)

    def _finish_emotion(self):
        if not self.emotion_task.done() and time.monotonic() < self.deadline:
            return
        emotion = self.emotion_task.result() if self.emotion_task.done() else None
        self.emotion_task.cancel()
        self.emotion_task = None
        text, source = self.waiting_text
        self.waiting_text = None
        self._send_text(text, source, emotion)

    def _send_text(self, text, source, emotion):
        if self.cancelled.is_set():
            return
        self._publish("LISTENING", final_text=text, partial_text="", asr_source=source, emotion=emotion)
        if self.bridge is None:
            self._reset("bridge_not_bound")
            return
        self.pending = uuid4().hex
        request = {"request_id": self.pending, "user_id": self.user, "text": self.m.voice.follow_up_question(text)}
        if emotion and self.cfg.emotion_enabled:
            request["emotion"] = emotion
        if self.cancelled.is_set():
            self.pending = None
            return
        try:
            if self.bridge.submit_text(request) != self.pending:
                self._reset("invalid_request_id")
                return
        except Exception:
            self._reset("submit_failed")
            return
        self.next_poll = time.monotonic()
        self.deadline = self.next_poll + self.cfg.reply_timeout_sec
        self._publish("WAITING_LLM", request_id=self.pending)

    def _poll(self):
        now = time.monotonic()
        if now >= self.deadline:
            self._reset("reply_timeout")
            return
        if now < self.next_poll:
            return
        self.next_poll = now + self.cfg.poll_sec
        try:
            reply = self.bridge.poll_reply(self.pending)
        except Exception:
            self._reset("poll_failed")
            return
        if self.cancelled.is_set() or reply is None:
            return
        if not isinstance(reply, dict):
            self._reset("invalid_reply")
            return
        if reply.get("request_id") != self.pending or reply.get("status") == "pending":
            return
        if time.monotonic() >= self.deadline:
            self._reset("reply_timeout")
            return
        status, text = reply.get("status"), reply.get("text")
        request_id, self.pending = self.pending, None
        if status != "completed" or not isinstance(text, str) or not 0 < len(text.strip()) <= 500:
            self._reset("reply_failed" if status in ("failed", "cancelled") else "invalid_reply")
            return
        self._publish("SYNTHESIZING", reply_text=text.strip(), reply_tone=reply.get("tone"))
        self.continue_after_reply = self.cfg.continuous and reply.get("continue_listening", True)
        self.deadline = time.monotonic() + self.m.voice.llm_ttl
        tts = self.m.voice.reply_tts
        if tts is None and self.cfg.styled_replies:
            offset = reply.get("rate", 0)
            rate = self.m.voice.rate + (offset if type(offset) is int and offset in (-2, 2) else 0)
            rate = max(-10, min(10, rate))
            tts = styled_reply_tts(reply.get("tone"), voice=self.m.voice.voice, rate=rate,
                                   backend=self.m.reply_backend, cancel=self.cancelled)
            if tts is None and reply.get("tone") == "neutral" and sys.platform == "darwin":
                tts = mac_reply_wav
        spoken = text.strip()
        if not self.cfg.styled_replies:
            spoken = spoken.replace("【合成演示】", "测试档案，").replace("当前个人 EAR 基线为", "眼睛开合基线是")
            spoken = spoken.replace("上游风险状态为", "当前风险状态为").replace("当前 EAR 为", "眼睛开合值为")
        self.tts = self.m.voice.play_llm_text(spoken, tts=tts, request_id=request_id,
                                             cancel_event=self.cancelled)

    def _synthesizing(self):
        if not self.tts.done():
            if time.monotonic() >= self.deadline:
                self._reset("synthesis_timeout")
            return
        try:
            playback = self.tts.result()
        except Exception:
            self._reset("synthesis_failed")
            return
        if not playback:
            self._reset("reply_dropped")
            return
        self._publish("SPEAKING")

    def _speaking(self):
        if self.cancelled.is_set():
            return
        with self.m.lock:
            active = self.m.voice._has_reply(self.cancelled)
            outcome = self.m.voice._reply_outcome
        if not active:
            self._reset(None if outcome == "played" else "playback_failed",
                        follow_up=self.continue_after_reply and outcome == "played")
