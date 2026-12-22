"""Asynchronous critical reminders with session-scoped delivery."""
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from threading import Lock
from time import monotonic, perf_counter
from typing import Protocol

from .generation import InteractionText, REMINDERS


class ReminderSink(Protocol):
    """Local, quick handoff callbacks; no network work in tone or speak."""

    def tone(self, level: int) -> None: ...

    def speak(self, text: str, voice_style: str) -> str | None: ...


@dataclass(frozen=True)
class DeliveryResult:
    """Outcome of one sink handoff attempt, separate from physical playback."""

    outcome: str
    route: str | None
    finished_at: float = field(default_factory=perf_counter)


class ReminderDispatcher:
    def __init__(self, text: InteractionText, sink: ReminderSink, *,
                 critical_cooldown_sec: float = 25, warning_cooldown_sec: float = 5,
                 tone_retry_sec: float = .5,
                 clock=monotonic):
        if any(not isfinite(v) or v < 0 for v in
               (critical_cooldown_sec, warning_cooldown_sec, tone_retry_sec)):
            raise ValueError("Cooldowns and retry delay must be finite and nonnegative")
        self.text = text
        self.sink = sink
        self.clock = clock
        self.cooldown = {1: warning_cooldown_sec, 2: critical_cooldown_sec}
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smartdms-reminder")
        self.lock = Lock()
        self.session = None
        self.epoch = 0
        self.last = {}
        self.pending = None
        self.pending_receipt = None
        self.tone_retry_sec = tone_retry_sec
        self.tone_retry_at = None
        self.closed = False

    def activate(self, session_id: str | None) -> None:
        """Call on every session change, even when there is no active warning."""
        with self.lock:
            if self.closed:
                raise RuntimeError("Reminder dispatcher is closed")
            if self.session != session_id:
                self.session = session_id
                self.epoch += 1
                self.last.clear()
                self.tone_retry_at = None
                self._complete(self.pending_receipt, "cancelled", None)
                activate = getattr(self.sink, "activate", None)
                if activate is not None:
                    activate(session_id)

    def notify(self, session_id: str, level: int | None, context: dict | None = None, *,
               voice_style: str | None = None, receipt: Future[DeliveryResult] | None = None) -> str:
        """Optionally complete a fresh receipt for an accepted audio attempt."""
        if level is not None and (type(level) is not int or level not in (0, 1, 2)):
            raise ValueError("Invalid upstream risk level")
        if level is None or level == 0:
            return "ignored"
        with self.lock:
            if receipt is not None and receipt.done():
                raise ValueError("A delivery receipt must be fresh")
            if self.closed or self.session is None or session_id != self.session:
                return "stale"
            now = self.clock()
            if level in self.last and now-self.last[level] < self.cooldown[level]:
                return "cooldown"
            if level == 1:
                if self.tone_retry_at is not None and now < self.tone_retry_at:
                    return "retry_backoff"
                handed_off = self._tone(1)
                if handed_off:
                    self.last[level] = now
                    self.tone_retry_at = None
                else:
                    self.tone_retry_at = now + self.tone_retry_sec
                self._complete(receipt, "handed_off" if handed_off else "failed", "tone")
                return "tone" if handed_off else "audio_unavailable"
            self.last[level] = now
            if self.pending and not self.pending.done():
                handed_off = self._tone(2)
                self._complete(receipt, "handed_off" if handed_off else "failed", "busy_tone")
                return "busy_tone" if handed_off else "audio_unavailable"
            payload = deepcopy(context) if context is not None else {}
            style = voice_style if voice_style in ("warm", "brief") else "default"
            self.pending_receipt = receipt
            self.pending = self.worker.submit(self._render, self.epoch, payload, style, receipt)
            return "queued"

    def cancel_delivery(self, receipt: Future[DeliveryResult]) -> bool:
        """Invalidate a tracked request before it is handed to the sink."""
        with self.lock:
            return self._complete(receipt, "cancelled", None)

    @staticmethod
    def _complete(receipt, outcome, route):
        if receipt is None or receipt.done():
            return False
        receipt.set_result(DeliveryResult(outcome, route))
        return True

    def _tone(self, level):
        try:
            self.sink.tone(level)
        except Exception:
            return False
        return True

    def _render(self, epoch, context, style, receipt):
        try:
            text = self.text.reminder(context).text
        except Exception:
            text = REMINDERS["attention"]
        with self.lock:
            if self.closed or epoch != self.epoch or (receipt is not None and receipt.done()):
                self._complete(receipt, "cancelled", None)
                return
            try:
                route = self.sink.speak(text, style)
            except Exception:
                handed_off = self._tone(2)
                self._complete(receipt, "handed_off" if handed_off else "failed", "fallback_tone")
            else:
                self._complete(receipt, "handed_off", route or "speech")

    def close(self):
        """Invalidate pending speech. Wait for the injected provider to return."""
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self._complete(self.pending_receipt, "cancelled", None)
        try:
            close = getattr(self.sink, "close", None)
            if close is not None:
                close()
        finally:
            self.worker.shutdown(wait=True, cancel_futures=True)
