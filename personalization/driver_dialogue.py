"""Nonblocking driver Q&A adapter for the team's single-turn LLMBridge."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
import sys

from interaction.dialogue.llm_bridge import Reply, Request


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


class DriverDialogueBridge:
    def __init__(self, session):
        self.session = session
        self._lock = Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="driver-qa")
        self._pending = None
        self._closed = False

    def submit_text(self, request: Request) -> str:
        key = request["request_id"]
        with self._lock:
            if self._closed or self._pending is not None:
                raise RuntimeError("Driver dialogue unavailable")
            scope = self.session.capture_question(request["user_id"])
            cancelled = Event()
            future = self._worker.submit(self.session.answer, request["text"],
                                         scope=scope, cancelled=cancelled.is_set)
            self._pending = (key, scope, cancelled, future)
        return key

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
            tone = result["tone"]
            profile = scope.snapshot.profile
            if (tone == "neutral" and scope.snapshot.risk_level == 0 and profile
                    and profile.voice_style in ("warm", "calm", "reassuring", "supportive")):
                tone = profile.voice_style
            return {"request_id": key, "status": "completed", "text": result["text"], "tone": tone}

    def _cancel(self):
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
