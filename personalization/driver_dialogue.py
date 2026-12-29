"""Nonblocking driver Q&A adapter for the team's single-turn LLMBridge."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from threading import Event, Lock
from time import monotonic
from uuid import uuid4
import sys

from interaction.dialogue.llm_bridge import Reply, Request
from interaction.driver_questions import question_intent
from interaction.player import PygamePlayer


def prepare_speech_runtime():
    """Load the matching Sherpa native runtime before Windows resolves its system DLL."""
    if sys.platform != "win32":
        return
    from ctypes import WinDLL
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        core = distribution("sherpa-onnx-core")
    except PackageNotFoundError as error:
        raise RuntimeError("缺少 sherpa-onnx-core，请安装项目语音依赖") from error
    dll = core.locate_file("sherpa_onnx/lib/onnxruntime.dll")
    if not dll.is_file():
        raise RuntimeError("缺少 Sherpa 随附的 ONNX Runtime")
    WinDLL(str(dll.resolve()))


class ReviewPlayer(PygamePlayer):
    """Observe review timing without changing the audio passed to the recognizer."""

    def __init__(self, directory):
        super().__init__()
        self.path = directory / f"voice-timing-{uuid4().hex}.jsonl"
        self.turn = 0
        self.answered_at = None
        self.last_voice = None
        self.vad = None

    def observe(self, audio, rate):
        if rate not in (8000, 16000, 32000, 48000):
            return
        import numpy as np
        import webrtcvad

        if self.vad is None:
            self.vad = webrtcvad.Vad(2)
        now = monotonic()
        size = rate // 50
        for offset in range(0, len(audio) - size + 1, size):
            frame = audio[offset:offset + size]
            pcm = np.clip(frame * 32768, -32768, 32767).astype("<i2")
            if self.vad.is_speech(pcm.tobytes(), rate):
                self.last_voice = now - (len(audio) - offset - size) / rate

    def submitted(self):
        self.turn += 1
        self.speech_end = self.last_voice
        self.last_voice = self.vad = None
        self.submitted_at = monotonic()
        self.answered_at = None

    def answered(self, source):
        self.source = source
        self.answered_at = monotonic()

    def play(self, audio, cancel):
        if cancel.is_set():
            return
        start = monotonic()
        super().play(audio, cancel)
        end = monotonic()
        if self.answered_at is None:
            return
        record = {
            "turn": self.turn, "source": self.source, "outcome": "cancelled" if cancel.is_set() else "played",
            "latency_ms": round((start - self.speech_end) * 1000) if self.speech_end else None,
            "endpoint_ms": round((self.submitted_at - self.speech_end) * 1000) if self.speech_end else None,
            "answer_ms": round((self.answered_at - self.submitted_at) * 1000),
            "tts_queue_ms": round((start - self.answered_at) * 1000),
            "duration_ms": round((end - start) * 1000),
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"第{self.turn}轮 {self.source} 等待 {record['latency_ms']} 毫秒", flush=True)


class DriverDialogueBridge:
    def __init__(self, session, *, review=False, assistant=None, timing=None, context=False, report_chat=False):
        self.session = session
        self.review = review
        self.assistant = assistant if review else None
        self.report_chat = bool(report_chat and self.assistant)
        self._history = deque(maxlen=4) if (context or self.report_chat) and self.assistant else None
        self.timing = timing
        self.finished = Event()
        self._lock = Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="driver-qa")
        self._pending = None
        self._closed = False

    def transcription_for(self, user_id, cancelled):
        if self.review:
            return None
        try:
            transcribe = self.session.transcription_for(user_id, cancelled)
        except ValueError:
            return None
        if transcribe is None:
            return None

        def schedule(blocks, rate):
            with self._lock:
                if not self._closed and not cancelled.is_set():
                    return self._worker.submit(transcribe, blocks, rate)

        return schedule

    def submit_text(self, request: Request) -> str:
        key = request["request_id"]
        with self._lock:
            if self._closed or self._pending is not None:
                raise RuntimeError("Driver dialogue unavailable")
            capture = self.session.capture_report_question if self.review else self.session.capture_question
            scope = capture(request["user_id"])
            if self.review and request["text"].strip(" 。！？,.!?") in ("结束对话", "结束测试", "停止对话"):
                if self._history is not None:
                    self._history.clear()
                self.finished.set()
                return key
            if self.timing:
                self.timing.submitted()
            cancelled = Event()
            future = self._worker.submit(self._answer, request["text"], scope, cancelled)
            self._pending = (key, scope, cancelled, future)
        return key

    def _answer(self, text, scope, cancelled):
        if self.report_chat:
            return self._report_answer(text, scope, cancelled)
        result = self.session.answer(text, scope=scope, cancelled=cancelled.is_set)
        if self.assistant is None or result.get("continue_listening") is not False:
            return result

        def permitted():
            return not cancelled.is_set() and self.session.question_current(scope)

        history = ()
        if self._history is not None:
            if question_intent(text) is not None:
                return {"text": "这项信息需要在驾驶监测时查询。", "source": "local", "tone": "neutral"}
            with self._lock:
                history = list(self._history)
        response = self.assistant.assistant_reply(text, permitted=permitted, history=history,
                                                  tone=result["tone"], brief=result.get("brief", False))
        if response and permitted():
            return {"text": response, "source": "deepseek", "tone": result["tone"],
                    "rate": result.get("rate", 0), "question": text}
        return {"text": "这次没能连接到自由问答服务。", "source": "local", "tone": "neutral",
                "continue_listening": False}

    def _report_answer(self, text, scope, cancelled):
        def permitted():
            return not cancelled.is_set() and self.session.question_current(scope)

        if not permitted():
            return {"source": "discarded"}
        report = self.session.report_for_chat(scope)
        with self._lock:
            history = list(self._history)
        answer = self.assistant.assistant_reply(text, permitted=permitted, report=report, history=history)
        if not permitted():
            return {"source": "discarded"}
        if answer:
            return {"text": answer, "source": "deepseek", "tone": "neutral", "question": text}
        result = self.session.answer(text, scope=scope, cancelled=cancelled.is_set)
        if result["source"] != "discarded":
            message = ("请问具体的报告事件或判断依据。" if result.get("continue_listening") is False
                       else result["text"])
            result.update(text="DeepSeek 暂时不可用，已切回本地复盘。" + message, continue_listening=True)
        return result

    def poll_reply(self, request_id: str) -> Reply | None:
        with self._lock:
            if not self._pending or self._pending[0] != request_id:
                return None
            key, scope, cancelled, future = self._pending
            if cancelled.is_set() or not self.session.question_current(scope):
                self._cancel()
                return {"request_id": key, "status": "cancelled"}
            if not future.done():
                return None
            self._pending = None
            try:
                result = future.result()
            except Exception:
                return {"request_id": key, "status": "failed"}
            if result["source"] == "discarded" or not self.session.question_current(scope):
                return {"request_id": key, "status": "cancelled"}
            if self._history is not None:
                if result["source"] == "deepseek":
                    self._history.extend(({"role": "user", "content": result["question"]},
                                          {"role": "assistant", "content": result["text"]}))
                else:
                    self._history.clear()
            if self.timing:
                self.timing.answered(result["source"])
            return {"request_id": key, "status": "completed", "text": result["text"], "tone": result["tone"],
                    "rate": result.get("rate", 0),
                    "continue_listening": result.get("continue_listening", True)}

    def _cancel(self):
        if self._history is not None:
            self._history.clear()
        if self._pending:
            _, _, cancelled, future = self._pending
            cancelled.set()
            future.cancel()
            self._pending = None

    def cancel_request(self, request_id: str) -> None:
        with self._lock:
            if self._pending and self._pending[0] == request_id:
                self._cancel()

    def close(self):
        with self._lock:
            self._closed = True
            self._cancel()
        self._worker.shutdown(wait=False, cancel_futures=True)


def run_report_voice(session, config, *, seconds=180, assistant=None, context=False):
    """Use a fresh playback queue with the finished report, after capture has stopped."""
    from interaction import VoiceManager

    prepare_speech_runtime()
    user = session.profile["user_id"]
    session.capture_report_question(user)
    settings = {**config, "dialogue": {**config.get("dialogue", {}), "enabled": True,
                                        "continuous": True, "cloud_vad": False, "poll_sec": .05}}
    if sys.platform == "darwin":
        from pygame import mixer
        from utils import resolve_path

        if not mixer:
            raise RuntimeError("pygame.mixer unavailable")
        if settings["dialogue"].get("asr_dir") == "weights/asr" and resolve_path(
                "weights/asr_zh_2025/encoder.int8.onnx").is_file():
            settings["dialogue"]["asr_dir"] = "weights/asr_zh_2025"
        settings["dialogue"]["speech_timeout_sec"] = 12
    with ExitStack() as stack:
        player = ReviewPlayer(session.directory)
        bridge = DriverDialogueBridge(session, review=True, assistant=assistant, timing=player,
                                      context=context, report_chat=assistant is not None)
        stack.callback(bridge.close)
        voice = VoiceManager(settings, player=player)
        stack.callback(voice.close)
        voice.dialogue.audio_observer = player.observe
        voice.set_llm_bridge(bridge)
        voice.sync_risk({"risk_level": 0}, user)
        voice.start_dialogue().result(15)
        print("说“你好小安”，停半秒后提问。播报结束后可以直接追问。说“结束对话”退出。", flush=True)
        print(f"计时记录 {player.path}", flush=True)
        deadline = monotonic() + seconds
        previous = None
        while monotonic() < deadline and not bridge.finished.is_set():
            status = voice.get_dialogue_status()
            state = status["state"]
            if state == "ERROR":
                raise RuntimeError("报告语音问答失败")
            if state != previous:
                previous = state
                if state == "SYNTHESIZING":
                    print(status["reply_text"], flush=True)
                    deadline = monotonic() + seconds
                elif state == "LISTENING" and not status["keyword"]:
                    print("可以继续追问。", flush=True)
            bridge.finished.wait(.05)
