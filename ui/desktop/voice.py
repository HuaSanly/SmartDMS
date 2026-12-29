"""桌面对话会话。复用管线内的语音管理器，界面轮询不依赖视频帧率。"""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Any

from utils import get_logger

if TYPE_CHECKING:
    from interaction import LLMBridge, VoiceManager

logger = get_logger(__name__)

_IDLE_SECONDS = 6
_MAX_MESSAGES = 6
_STATES = {
    "STOPPED": "已关闭", "STARTING": "正在开启", "IDLE": "等待唤醒",
    "LISTENING": "正在聆听", "TRANSCRIBING": "正在识别", "WAITING_LLM": "正在思考",
    "SYNTHESIZING": "正在回答", "SPEAKING": "正在回答", "PAUSED": "暂停聆听",
    "RESETTING": "正在准备", "STOPPING": "正在关闭", "ERROR": "开启失败",
}
_ERRORS = {
    "bridge_not_bound": "仅语音识别", "speech_timeout": "未听清",
    "audio_overflow": "录音中断", "transcription_cancelled": "识别中断",
    "reply_timeout": "回复超时", "reply_failed": "回复失败",
    "invalid_reply": "回复无效", "synthesis_failed": "合成失败",
    "playback_failed": "播放失败",
}


@dataclass(frozen=True)
class VoiceView:
    """麦克风开关与播报状态相互独立。"""

    state: str = "STOPPED"
    title: str = "已关闭"
    tone: str = "idle"
    hint: str = ""
    available: bool = False
    messages: tuple[tuple[str, str], ...] = ()

    mode: str = ""

    @property
    def listening_enabled(self) -> bool:
        return self.state not in ("STOPPED", "STOPPING", "ERROR")


class VoiceSession:
    """每条管线独享一份会话。只在持锁期间调用非阻塞接口，退出管线前解绑。"""

    def __init__(self, enabled: bool, bridge: LLMBridge | None = None) -> None:
        self.enabled = enabled
        self._bridge = bridge
        self._lock = Lock()
        self._manager: VoiceManager | None = None
        self._pipeline: Any = None
        self._previous = None
        self._messages: list[tuple[str, str]] = []
        self._clip = None
        self._manifest: Future | None = None
        self._expires = 0.0

    @contextmanager
    def attach(self, manager: VoiceManager | None, *, pipeline: Any = None) -> Iterator[None]:
        if manager is not None and self._bridge is not None:
            manager.set_llm_bridge(self._bridge)
        with self._lock:
            self._manager = manager
            self._pipeline = pipeline
        try:
            yield
        finally:
            with self._lock:
                self._manager = None
                self._pipeline = None

    def _dialogue(self) -> VoiceManager:
        if not self.enabled or self._manager is None:
            raise RuntimeError("语音对话不可用")
        return self._manager

    def toggle(self, enabled: bool) -> None:
        with self._lock:
            manager = self._dialogue()
            # 开启和释放设备均在对话线程完成，结果由 get_dialogue_status 返回。
            if enabled:
                if (self._bridge is None and self._pipeline is not None
                        and getattr(self._pipeline, "driver_session", None) is not None
                        and hasattr(self._pipeline, "start_driver_dialogue")):
                    self._pipeline.start_driver_dialogue()
                else:
                    manager.start_dialogue()
            else:
                manager.stop_dialogue()

    def preview(self, style):
        from identity.enrollment import STYLES
        from interaction.reply_speech import reply_wav

        with self._lock:
            if self._manager is None:
                raise RuntimeError("语音提醒尚未就绪")
            return self._manager.play_llm_text(STYLES[style][1], tts=lambda text: reply_wav(text, tone=style))

    def settings(self) -> tuple[dict, Future]:
        with self._lock:
            manager = self._dialogue()
            return manager.get_dialogue_status(), manager.list_microphones()

    def configure(self, device: int | None, words: list[str]) -> None:
        with self._lock:
            manager = self._dialogue()
            manager.set_wake_words(words)
            manager.select_microphone(device)

    def set_wake_words(self, words: list[str] | tuple[str, ...]) -> bool:
        with self._lock:
            if not self.enabled or self._manager is None:
                return False
            self._manager.set_wake_words(list(words))
            return True

    def _update_dialogue(self, status: dict) -> None:
        state = status["state"]
        question = status.get("final_text") or status.get("partial_text") or ""
        reply = status.get("reply_text") or ""
        current = state, question, reply
        if current == self._previous:
            return
        self._previous = current
        # 危险打断会清空上游文本，保留已经显示的内容，直到下一轮开始。
        if state in ("LISTENING", "TRANSCRIBING") or question or reply:
            self._messages = [("我", question)] if question else []
            if reply:
                self._messages.append(("小安", reply))
        elif state in ("STOPPED", "STOPPING", "STARTING", "ERROR") or (
            state == "RESETTING" and not status.get("danger")
        ):
            self._messages = [line for line in self._messages if line[0] == "预警"]
        self._expires = time.monotonic() + _IDLE_SECONDS

    def _update_warning(self, manager: VoiceManager, playback: dict) -> str | None:
        """按实际播放的库和编号取文案，兼容重复提醒、语音库回退和无文案 WAV。"""
        local = playback.get("source") == "local"
        status = playback.get("status") if local else None
        clip = (playback["library"], playback["id"]) if status in ("playing", "played") else None
        if clip and clip != self._clip:
            self._clip = clip
            self._manifest = manager.get_voice_library_info(clip[0])
        if self._manifest is not None and self._manifest.done():
            try:
                info = self._manifest.result()
                text = info["clips"][self._clip[1]].get("text")
            except Exception:
                logger.warning("无法读取预警语音文案", exc_info=True)
                text = None
            self._manifest = None
            self._messages.append(("预警", text or "本条语音未提供文字"))
            self._messages = self._messages[-_MAX_MESSAGES:]
            self._expires = time.monotonic() + _IDLE_SECONDS
        if not clip and self._manifest is None:
            self._clip = None
        return status

    def read(self) -> VoiceView:
        with self._lock:
            manager = self._manager
            has_driver_dialogue = (
                self._bridge is None
                and getattr(self._pipeline, "driver_session", None) is not None
            )
            if manager is None:
                return VoiceView() if self.enabled else VoiceView(title="未启用", hint="请检查语音配置")
            status = manager.get_dialogue_status()
            self._update_dialogue(status)
            playback = self._update_warning(manager, manager.get_playback_status() or {})

        state = status["state"]
        error = status.get("last_error")
        title = _STATES.get(state, "已关闭")
        hint = "唤醒词：" + "、".join(status.get("wake_words", ()))
        if not status.get("bridge_bound") and not has_driver_dialogue:
            hint += "\n未连接大模型，可使用本地语音识别。"
        tone = "idle" if state in ("STOPPED", "STOPPING", "PAUSED") else "normal"
        if not self.enabled:
            title, hint = "未启用", "请在配置中启用语音对话"
        elif state == "ERROR":
            tone, hint = "warning", error or "请检查麦克风和语音模型"
        elif state == "IDLE" and error and time.monotonic() < self._expires:
            title = _ERRORS.get(error, "对话失败")
            if error != "bridge_not_bound":
                tone = "warning"
        if playback == "playing":
            title, tone = "预警播报中", "danger"
            self._expires = time.monotonic() + _IDLE_SECONDS
        elif playback == "failed":
            title, tone, hint = "预警播放失败", "warning", "请检查语音库和播放设备"
        elif state in ("IDLE", "STOPPED", "ERROR", "PAUSED") and time.monotonic() >= self._expires:
            self._messages.clear()
        mode = "个性化助手" if has_driver_dialogue else (
            "大模型助手" if self._bridge is not None or status.get("bridge_bound") else "仅语音识别")
        return VoiceView(state, title, tone, hint, self.enabled, tuple(self._messages), mode if self.enabled else "")
