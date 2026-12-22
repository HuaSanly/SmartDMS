"""Run one local voice question at a time and prioritize risk audio."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from queue import SimpleQueue
from threading import Lock
from time import monotonic

from .driver_questions import answer_question


class VoiceTurns:
    def __init__(self, speech, player, *, answer=answer_question, risk_playing=lambda: False,
                 clock=monotonic, quiet_sec=5):
        self.speech = speech
        self.player = player
        self.answer = answer
        self.clock = clock
        self.quiet_sec = quiet_sec
        self.risk_playing = risk_playing
        self.lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smartdms-questions")
        self.messages = SimpleQueue()
        self.pending = None
        self.session = None
        self.risk = None
        self.context = None
        self.upstream = None
        self.style = "default"
        self.epoch = 0
        self.blocked_until = 0
        self.closed = False

    def update(self, session, risk, *, context=None, upstream=None, style="default"):
        with self.lock:
            if self.closed:
                return
            if session != self.session:
                self._interrupt("驾驶员身份片段已变更。")
                self.context = None
            elif risk in (1, 2) and self.risk not in (1, 2):
                self._interrupt("风险提醒优先，已中止语音问答。")
            self.session = session
            self.risk = risk
            if context is not None:
                self.context = deepcopy(context)
            self.upstream = deepcopy(upstream)
            self.style = style if style in ("warm", "brief") else "default"

    def _interrupt(self, message):
        self.epoch += 1
        try:
            self.player.stop()
        except Exception:
            # A failed answer player must not prevent the warning sink from running.
            self.messages.put(("status", "问答音频设备未能确认停止。"))
        self.messages.put(("reset", message))

    def preempt(self):
        """Invoke immediately before a warning is handed to its audio sink."""
        with self.lock:
            if not self.closed:
                self.blocked_until = max(self.blocked_until, self.clock() + self.quiet_sec)
                self._interrupt("风险提醒优先，已中止语音问答。")

    def _available(self):
        return (not self.closed and self.session is not None and self.context is not None
                and self.risk not in (1, 2) and self.clock() >= self.blocked_until
                and not self.risk_playing())

    def begin(self):
        with self.lock:
            if not self._available() or (self.pending is not None and not self.pending.done()):
                return None
            self.player.stop()
            return self.epoch

    def valid(self, token):
        with self.lock:
            return token == self.epoch and self._available()

    def submit(self, token, wav):
        with self.lock:
            if (token != self.epoch or not self._available()
                    or (self.pending and not self.pending.done())):
                return None
            self.pending = self.worker.submit(self._respond, token, wav)
            return self.pending

    def _respond(self, token, wav):
        try:
            if not self.valid(token):
                return None
            question, confidence = self.speech.recognize(wav)
            with self.lock:
                if token != self.epoch or not self._available():
                    return None
                if not question:
                    self.messages.put(("status", "没有识别到可回答的问题。可询问风险、基线、历史、提醒原因或前方路况。"))
                    return None
                context, upstream = self.context, self.upstream
                style = self.style
            answer = self.answer(question, context, upstream=upstream)
            with self.lock:
                if token != self.epoch or not self._available():
                    return None
                self.messages.put(("transcript", (question, answer)))
            audio = self.speech.synthesize(answer, style)
            with self.lock:
                if token != self.epoch or not self._available():
                    return None
                self.player.play(audio)
                self.messages.put(("answer", (question, answer)))
                return {"question": question, "confidence": confidence, "answer": answer, "audio": audio}
        except Exception:
            with self.lock:
                if token == self.epoch and self._available():
                    self.messages.put(("status", "本地语音处理或播放失败，请检查 Windows 中文语音和音频设备。"))
            return None

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self._interrupt("语音问答已结束。")
        self.worker.shutdown(wait=True, cancel_futures=True)


class PriorityReminders:
    """Wrap the existing L1/L2 sink, with independent risk and answer channels."""

    def __init__(self, turns, reminders):
        self.turns = turns
        self.reminders = reminders

    def tone(self, level):
        self.turns.preempt()
        return self.reminders.tone(level)

    def speak(self, text, style):
        self.turns.preempt()
        return self.reminders.speak(text, style)

    def activate(self, session_id):
        self.turns.update(session_id, None)
        self.reminders.activate(session_id)

    def close(self):
        self.turns.update(None, None)
        self.reminders.close()
