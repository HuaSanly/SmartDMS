"""One driver trip with identity segments, upstream warnings and delivery audit."""
from concurrent.futures import Future
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

from identity.contracts import HistoricalEvent
from identity.service import IdentityResult
from interaction import InteractionText, ReminderDispatcher
from .context import build_context
from .engine import DriverMemory
from .repository import Episode, MemoryStore
from .state import FrameObservations, from_modules
from .trip_audit import TripAudit, audit_path

COOLDOWN_SEC = {1: 5.0, 2: 25.0}
RETRY_DELAYS_SEC = (.5, 1.0)


@dataclass(frozen=True)
class TripFrame:
    frame_id: int
    timestamp: float
    identity: IdentityResult | None
    observations: FrameObservations | None = None
    observed_response: str | None = None
    calibration_approved: bool = False
    risk_level: int | None = None


@dataclass(frozen=True)
class WarningEvent:
    episode_id: str
    event_type: str = "fatigue"
    ended: bool = False
    level: int = 1
    should_notify: bool | None = None  # Missing retains the legacy reminder behavior.


@dataclass
class Attempt:
    audit_id: int
    event: WarningEvent
    receipt: Future
    started_at: float
    cancel_reason: str | None = None
    cancelled_at: float | None = None


class IdentityGate:
    """Require two adjacent matches to switch away from the last driver."""

    def __init__(self):
        self.confirmed = None
        self.candidate = None

    def update(self, identity, timestamp):
        profile = identity.profile if identity and identity.status == "matched" else None
        if profile is None:
            self.candidate = None
            return None, False
        user_id = profile.user_id
        if self.confirmed is None or self.confirmed == user_id:
            self.confirmed = user_id
            self.candidate = None
            return identity, False
        if self.candidate is not None:
            candidate_id, candidate_at = self.candidate
            if user_id == candidate_id and timestamp - candidate_at <= 0.5:
                self.confirmed = user_id
                self.candidate = None
                return identity, True
        self.candidate = (user_id, timestamp)
        return None, False


class RecordingSink:
    def __init__(self, clock):
        self.clock = clock
        self.tones = []
        self.speech = []

    def tone(self, level):
        self.tones.append((self.clock(), level))

    def speak(self, text, voice_style):
        self.speech.append((self.clock(), text, voice_style))


class DriverTrip:
    """Own one trip, with a fresh memory file and a separate delivery audit."""

    def __init__(self, path, *, source, sink=None, text=None, audit_file=None):
        if audit_file is None and path.exists():
            raise FileExistsError("Use a new memory database for each trip")
        audit_file = audit_file or audit_path(path)
        if audit_file.exists():
            raise FileExistsError("Use a new audit database for each trip")
        self.memory = DriverMemory(MemoryStore(path), source=source)
        self.audit = TripAudit(audit_file)
        self.clock = 0.0
        self.sink = sink if sink is not None else RecordingSink(lambda: self.clock)
        self.dispatcher = ReminderDispatcher(
            text if text is not None else InteractionText(),
            self.sink, clock=lambda: self.clock, warning_cooldown_sec=0,
            critical_cooldown_sec=0, tone_retry_sec=0,
        )
        self.identity = IdentityGate()
        self.last_handoff = {}
        self.ended_events = set()
        self.event_types = {}
        self.detected_in_segment = set()
        self.pending = {}
        self.failed = {}
        self.last_decision_available = None
        self.closed = False

    def step(self, frame, events=(), *, prepared_identity=None):
        if self.closed:
            raise RuntimeError("Trip is closed")
        events = tuple(events)
        self._validate(frame, events)
        self._collect()
        identity, switched = (self.identity.update(frame.identity, frame.timestamp)
                              if prepared_identity is None else prepared_identity)
        observations = frame.observations or from_modules(frame.frame_id, frame.timestamp)
        prior = self.memory.session
        driver = identity.profile.user_id if identity else None
        if prior and prior.user_id != driver:
            self._cancel("identity_changed", at=frame.timestamp)
        for event in events:
            self._cancel("event_ended" if event.ended else "level_changed", at=frame.timestamp,
                         episode_id=event.episode_id, except_level=None if event.ended else event.level)
        self._collect()
        self.clock = frame.timestamp
        active = [event for event in events if not event.ended]
        risk = frame.risk_level
        if active:
            risk = max(event.level for event in active) if risk is None else risk
        snapshot = self.memory.ingest(
            observations, identity, risk_level=risk,
            calibration_approved=frame.calibration_approved,
        )
        session_id = snapshot.session.session_id
        if not prior or prior.session_id != session_id:
            self.audit.segment(session_id)
            self.detected_in_segment.clear()
            self.dispatcher.activate(session_id)
        if switched:
            self.last_handoff.clear()
            self.failed.clear()
        updates = []
        for event in active:
            prior_event = self.event_types.get(event.episode_id)
            if prior_event is None:
                updates.append(("event_opened", event))
            elif prior_event[1] != event.level:
                self.failed.pop((event.episode_id, prior_event[1]), None)
                updates.append(("level_changed", event))
            elif event.should_notify is True:
                updates.append(("reminder_requested", event))
            self.event_types[event.episode_id] = (event.event_type, event.level)
            detection = (event.episode_id, event.level)
            if detection not in self.detected_in_segment:
                self._record(snapshot, event, "detected")
                self.detected_in_segment.add(detection)
        if frame.observed_response is not None:
            self._record_response(snapshot, frame.observed_response)
        outcomes = {}
        for event in sorted(events, key=lambda item: -item.level):
            if event.ended and event.episode_id not in self.ended_events:
                updates.append(("event_ended", event))
            outcomes[event.episode_id] = self._dispatch(snapshot, event)
        decision_available = risk is not None
        if decision_available != self.last_decision_available:
            kind = "decision_available" if decision_available else "decision_missing"
            self.audit.decision_update(session_id, frame.timestamp, kind)
            self.last_decision_available = decision_available
        for kind, event in updates:
            self.audit.decision_update(session_id, frame.timestamp, kind, event)
        return snapshot, outcomes

    def _dispatch(self, snapshot, event):
        episode_id = event.episode_id
        if event.ended:
            self.ended_events.add(episode_id)
            for level in COOLDOWN_SEC:
                self.last_handoff.pop((episode_id, level), None)
                self.failed.pop((episode_id, level), None)
            return "ended"
        key = (episode_id, event.level)
        if event.should_notify is False and key not in self.failed:
            return "recorded_only"
        previous = self.last_handoff.get(key)
        if previous is not None and self.clock - previous < COOLDOWN_SEC[event.level]:
            return "cooldown"
        if key in self.pending:
            return "pending"
        failures, retry_at = self.failed.get(key, (0, 0))
        if failures > len(RETRY_DELAYS_SEC):
            return "retry_exhausted"
        if self.clock < retry_at:
            return "retry_backoff"
        receipt = Future()
        started_at = perf_counter()
        outcome = self.dispatcher.notify(
            snapshot.session.session_id, event.level, build_context(self.memory) if event.level == 2 else None,
            voice_style=snapshot.profile.voice_style if snapshot.profile else None,
            receipt=receipt,
        )
        audit_id = self.audit.submit(episode_id, snapshot.session.session_id, event.level, self.clock, outcome)
        self.pending[key] = Attempt(audit_id, event, receipt, started_at)
        self._collect()
        return outcome

    def _validate(self, frame, events):
        if (not isfinite(frame.timestamp) or frame.timestamp < 0 or
                (self.memory.last_at is not None and frame.timestamp <= self.memory.last_at)):
            raise ValueError("Replay timestamps must be finite and strictly increasing")
        if frame.observations and (frame.observations.frame_id, frame.observations.timestamp) != (
                frame.frame_id, frame.timestamp):
            raise ValueError("Observations must use the replay frame ID and timestamp")
        if frame.risk_level is not None and (
                type(frame.risk_level) is not int or frame.risk_level not in (0, 1, 2)):
            raise ValueError("Frame risk level must be absent or an integer 0–2")
        if len({event.episode_id for event in events}) != len(events):
            raise ValueError("An event ID may appear only once per frame")
        for event in events:
            if not event.episode_id or not event.event_type or type(event.level) is not int or event.level not in COOLDOWN_SEC:
                raise ValueError("An upstream event requires a stable ID, event type and risk level 1 or 2")
            if event.should_notify is not None and type(event.should_notify) is not bool:
                raise ValueError("should_notify must be a boolean")
            if event.ended and event.should_notify is True:
                raise ValueError("Ended events cannot request a reminder")
            prior = self.event_types.get(event.episode_id)
            if prior and prior[0] != event.event_type:
                raise ValueError("An upstream episode ID cannot change event type")
            if not event.ended and event.episode_id in self.ended_events:
                raise ValueError("A new episode must have a new upstream ID")
            if not event.ended and frame.risk_level is not None and frame.risk_level < event.level:
                raise ValueError("Frame risk is below an active upstream event level")

    def _cancel(self, reason, *, at, episode_id=None, except_level=None):
        for (key, level), attempt in self.pending.items():
            if (episode_id is None or episode_id == key) and level != except_level:
                if self.dispatcher.cancel_delivery(attempt.receipt):
                    attempt.cancel_reason = reason
                    attempt.cancelled_at = at

    def _collect(self):
        for key, attempt in tuple(self.pending.items()):
            if not attempt.receipt.done():
                continue
            result = attempt.receipt.result()
            if result.outcome == "handed_off":
                self._record(self.memory.snapshot, attempt.event, "warning")
                self.last_handoff[key] = self.clock
                self.failed.pop(key, None)
            elif result.outcome == "failed":
                failures = self.failed.get(key, (0, 0))[0] + 1
                delay = RETRY_DELAYS_SEC[min(failures, len(RETRY_DELAYS_SEC)) - 1]
                self.failed[key] = (failures, self.clock + delay)
            finished_sec = self.clock if attempt.cancelled_at is None else attempt.cancelled_at
            processing_ms = max(0.0, (result.finished_at - attempt.started_at) * 1000)
            self.audit.finish(attempt.audit_id, result.outcome, result.route, attempt.cancel_reason,
                              finished_sec, processing_ms)
            del self.pending[key]

    def _record_response(self, snapshot, episode_id):
        event_type, level = self.event_types.get(episode_id, (None, None))
        if (episode_id, level) not in self.detected_in_segment:
            raise ValueError("A response requires a recorded detection in the current identity segment")
        self._record(snapshot, WarningEvent(episode_id, event_type, level=level), "response")

    def _record(self, snapshot, event, kind):
        self.memory.record(Episode(
            event.episode_id,
            kind,
            HistoricalEvent(
                f"{snapshot.frame.frame_id}:{kind}:{event.episode_id}",
                snapshot.session.session_id,
                event.event_type,
                event.level,
                snapshot.frame.timestamp,
            ),
        ))

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._cancel("trip_ended", at=self.clock)
            self._collect()
        finally:
            try:
                self.dispatcher.close()
            finally:
                self.memory.finish()

    def wait_for_delivery(self, timeout):
        """Allow a demo or test to drain an outstanding request between frames."""
        if self.dispatcher.pending:
            self.dispatcher.pending.result(timeout=timeout)
        self._collect()
