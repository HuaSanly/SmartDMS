"""JSON-compatible allowlisted context. This module has no network client."""
from dataclasses import asdict
from statistics import median

from .baseline import METRICS
from .engine import DriverMemory
from .state import GAZE_TARGETS, number

EVENT_TYPES = {"fatigue", "distraction", "phone_use", "smoking", "eyes_closed", "yawn", "head_down"}
EVENT_METRICS = {"duration_sec", "ear", "mar", "perclos", "confidence"}
BEHAVIOR_LABELS = {"phone_use", "smoking", "drinking", "one_hand_driving", "yawn"}


def _numeric_fields(value):
    return {key: item if isinstance(item, bool) else number(item) for key, item in asdict(value).items()}


def _observation(channel, values):
    validity = channel.validity if channel.validity in {"valid", "invalid", "missing"} else "invalid"
    return {"validity": validity, "confidence": number(channel.confidence, 0, 1),
            "value": values(channel.value) if validity == "valid" and channel.value is not None else None}


def _series(frames, channel_name, field_name):
    samples = []
    for frame in frames:
        channel = getattr(frame, channel_name)
        if channel.validity == "valid" and channel.value is not None:
            value = number(getattr(channel.value, field_name))
            if value is not None:
                samples.append(value)
    return {"n": len(samples), "median": median(samples) if samples else None,
            "last_minus_first": samples[-1]-samples[0] if len(samples) >= 2 else None}


def build_context(memory: DriverMemory, *, event_limit: int = 5, snapshot=None, frames=None) -> dict:
    """Use current stream state only, with no stable IDs, free text, or absolute times."""
    if type(event_limit) is not int or not 0 <= event_limit <= 20:
        raise ValueError("Event limit must be an integer in [0,20]")
    if snapshot is None:
        snapshot = memory.snapshot
    if snapshot is None:
        raise ValueError("No active driver memory snapshot")
    frame = snapshot.frame

    def events(current):
        values = memory.store.episodes(snapshot.session, snapshot.source, current=current, limit=event_limit,
                                       as_of=frame.timestamp)
        groups = {}
        return [{"kind": entry.kind,
                 "episode_group": groups.setdefault((entry.event.session_id, entry.episode_key), len(groups)+1),
                 "event_type": entry.event.event_type if entry.event.event_type in EVENT_TYPES else "other",
                 "level": entry.event.level, "age_sec": round(frame.timestamp-entry.event.timestamp, 3),
                 "evidence": entry.event.metrics.get("native_type")
                 if entry.event.metrics.get("native_type") in ("eyes_closed", "drowsy_nod", "phone_use") else None,
                 "metrics": {k: v for k in EVENT_METRICS
                             if (v := number(entry.event.metrics.get(k))) is not None}} for entry in values]

    def gaze(value):
        # Omit vectors and expose only an agreed gaze label.
        return {"target": value.target if value.target in GAZE_TARGETS else None}

    def behaviors(values):
        return [{"label": b.label if b.label in BEHAVIOR_LABELS else "other",
                 "confidence": number(b.confidence, 0, 1), "duration_sec": number(b.duration_sec, 0)} for b in values[:10]]

    if frames is None:
        frames = memory.recent()
    baseline = snapshot.baseline
    baseline_context = None
    if baseline is not None:
        baseline_context = {"source": baseline.source, "revision": baseline.revision,
                            "values": {key: number(baseline.values[key]) for key in METRICS},
                            "n": baseline.sample_count}
    elif snapshot.profile and snapshot.profile.calibration.source == snapshot.source:
        calibration = snapshot.profile.calibration
        values = {"ear_base": number(calibration.ear_base, 0, 2),
                  "blink_rate_base": number(calibration.blink_rate_base, 0)}
        if any(value is not None for value in values.values()):
            baseline_context = {"source": calibration.source, "revision": None, "values": values, "n": None}
    previous = memory.store.previous_trip_warning(snapshot.session, snapshot.source)
    if previous and previous["warning"]:
        warning = previous["warning"]
        if warning["type"] not in EVENT_TYPES:
            warning["type"] = "other"
        if warning["evidence"] not in ("eyes_closed", "drowsy_nod", "phone_use"):
            warning["evidence"] = None
    return {
        "schema_version": 1,
        "previous_trip": previous,
        "provenance": snapshot.source,
        "identity": "verified" if snapshot.profile else "anonymous",
        "session_elapsed_sec": round(frame.timestamp-snapshot.session.started_at, 3),
        "risk_level": snapshot.risk_level,
        "current": {
            "head": _observation(frame.head, _numeric_fields),
            "eyes": _observation(frame.eyes, _numeric_fields),
            "gaze": _observation(frame.gaze, gaze),
            "fatigue": _observation(frame.fatigue, _numeric_fields),
            "behaviors": _observation(frame.behaviors, behaviors),
        },
        "baseline": baseline_context,
        "recent": {
            "frames": len(frames), "window_sec": round(frame.timestamp-frames[0].timestamp, 3),
            "ear": _series(frames, "eyes", "ear"), "perclos": _series(frames, "eyes", "perclos"),
            "yaw": _series(frames, "head", "yaw"),
        },
        "current_events": events(True),
        "historical_events": events(False),
    }
