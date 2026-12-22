"""Connect driver services to the existing public SmartDMS frame dictionary."""
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from identity.service import IdentityResult
from interaction.driver_questions import answer_question
from .baseline import METRICS
from .context import build_context
from .state import from_modules, number
from .trip import TripFrame, WarningEvent

_MISSING = object()


@dataclass(frozen=True)
class PreparedIdentity:
    timestamp: float
    result: IdentityResult | None
    resolution: tuple
    profile: dict | None


def _field(value, key, default=None):
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def _risk(value):
    if isinstance(value, Enum):
        return _risk(value.value) if type(value.value) is int else _risk(value.name)
    if isinstance(value, str):
        return {"NORMAL": 0, "WARNING_L1": 1, "CRITICAL_L2": 2}[value]
    if value is None or (type(value) is int and value in (0, 1, 2)):
        return value
    raise ValueError("Invalid upstream risk level")


class DriverPipelineAdapter:
    def __init__(self, trip):
        self.trip = trip
        self.pending = None

    def before_frame(self, identity_result, timestamp):
        """Provide the current verified profile mapping to perception and decision."""
        if self.trip.closed or number(timestamp, 0) is None or self.pending is not None or (self.trip.memory.last_at is not None and
                                       timestamp <= self.trip.memory.last_at):
            raise ValueError("Expected a new frame after processing the previous frame")
        resolution = self.trip.identity.update(identity_result, timestamp)
        verified = resolution[0]
        profile = None
        if verified:
            profile = verified.profile.as_pipeline_mapping()
            snapshot = self.trip.memory.snapshot
            baseline = (snapshot.baseline if snapshot and snapshot.session.user_id == verified.profile.user_id
                        else self.trip.memory.store.load_baseline(verified.profile.user_id, self.trip.memory.source))
            if baseline and baseline.updated_at <= timestamp:
                profile.update(baseline.values, calibration_source=baseline.source,
                               calibration_version=str(baseline.revision))
            elif verified.profile.calibration.source != self.trip.memory.source:
                profile.update(dict.fromkeys(METRICS), calibration_source="unavailable",
                               calibration_version=None)
        self.pending = PreparedIdentity(timestamp, identity_result, resolution, profile)
        return self.pending.profile

    def after_frame(self, state, *, behavior_ran=False, decision_ran=False,
                    calibration_approved=False, observed_response=None):
        """Persist actual observations; an upstream placeholder is treated as missing."""
        prepared = self.pending
        if prepared is None or state["timestamp"] != prepared.timestamp:
            raise ValueError("Prepare the identity for this frame before ingesting it")
        behavior = state.get("behaviors") if behavior_ran else None
        observations = from_modules(state["frame_id"], state["timestamp"], head=state.get("head"),
                                    eye=state.get("eye_gaze"), behaviors=behavior,
                                    behavior_confidence=state.get("behavior_confidence") if behavior_ran else None)
        risk = _risk(state.get("risk_level")) if decision_ran else None
        events = []
        if decision_ran:
            for event in state.get("active_events") or ():
                event_id = _field(event, "event_id")
                event_type = _field(event, "event_type")
                level = _risk(_field(event, "level", risk))
                ended = _field(event, "ended", False)
                notify = _field(event, "should_notify", _MISSING)
                if (not isinstance(event_id, str) or not event_id.strip()
                        or not isinstance(event_type, str) or not event_type.strip()
                        or type(ended) is not bool):
                    raise ValueError("Each decision event requires a stable string ID, type and boolean ended flag")
                if notify is not _MISSING and type(notify) is not bool:
                    raise ValueError("should_notify must be a boolean")
                events.append(WarningEvent(event_id, event_type, ended, level,
                                           None if notify is _MISSING else notify))
        frame = TripFrame(state["frame_id"], state["timestamp"], prepared.result, observations,
                          observed_response, calibration_approved, risk)
        result = self.trip.step(frame, events, prepared_identity=prepared.resolution)
        self.pending = None
        return result

    def answer(self, question):
        """Call on the frame owner thread, between frames."""
        return answer_question(question, build_context(self.trip.memory))
