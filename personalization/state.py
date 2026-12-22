"""Typed, validity-aware view of the existing SmartDMS perception payload."""
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Generic, TypeVar

T = TypeVar("T")
GAZE_TARGETS = {"forward", "left", "right", "down", "up", "mirror", "dashboard", "road", "unknown"}


@dataclass(frozen=True)
class Observation(Generic[T]):
    validity: str
    value: T | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class HeadPose:
    pitch: float | None
    yaw: float | None
    roll: float | None


@dataclass(frozen=True)
class Eyes:
    ear: float | None
    mar: float | None
    blink_rate: float | None
    perclos: float | None


@dataclass(frozen=True)
class Gaze:
    target: str | None
    vector: tuple[float, float, float] | None


@dataclass(frozen=True)
class Fatigue:
    fatigued: bool | None
    distracted: bool | None
    eye_closed_probability: float | None
    yawn_probability: float | None


@dataclass(frozen=True)
class Behavior:
    label: str
    confidence: float | None
    duration_sec: float | None


@dataclass(frozen=True)
class FrameObservations:
    frame_id: int
    timestamp: float
    head: Observation[HeadPose]
    eyes: Observation[Eyes]
    gaze: Observation[Gaze]
    fatigue: Observation[Fatigue]
    behaviors: Observation[tuple[Behavior, ...]]


def number(value, lower=float("-inf"), upper=float("inf")) -> float | None:
    if isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and lower <= value <= upper:
        return float(value)
    return None


def confidence(value) -> float | None:
    return number(value, 0, 1)


def flag(value) -> bool | None:
    return value if isinstance(value, bool) else None


def group(raw, value, fields):
    if raw is None:
        return Observation("missing")
    if (not isinstance(raw, Mapping) or raw.get("valid") is False or raw.get("detected") is False
            or all(v is None for v in fields)):
        return Observation("invalid")
    if "confidence" in raw and confidence(raw["confidence"]) is None:
        return Observation("invalid")
    return Observation("valid", value, confidence(raw.get("confidence")))


def from_modules(frame_id: int, timestamp: float, *, head=None, eye=None, behaviors=None,
                 behavior_confidence=None) -> FrameObservations:
    """Modules 1/2 map to head/eye; pass None when module 3 did not run."""
    if type(frame_id) is not int or frame_id < 0 or number(timestamp, 0) is None:
        raise ValueError("Expected a nonnegative integer frame ID and a finite Unix timestamp")
    h = head if isinstance(head, Mapping) else {}
    e = eye if isinstance(eye, Mapping) else {}
    angles = h.get("euler_angles")
    p = angles if isinstance(angles, Mapping) else {}
    pose = HeadPose(number(p.get("pitch"), -180, 180), number(p.get("yaw"), -180, 180),
                    number(p.get("roll"), -180, 180))
    eyes = Eyes(number(e.get("ear_avg"), 0, 2), number(e.get("mar"), 0, 3),
                number(e.get("blink_rate"), 0, 240), confidence(e.get("perclos")))
    target = e.get("gaze_target")
    target = getattr(target, "value", target)
    target = target.lower() if isinstance(target, str) else None
    if target not in GAZE_TARGETS or target == "unknown":
        target = None
    raw_vector = e.get("gaze_vector_3d")
    vec = None
    if raw_vector is not None and not isinstance(raw_vector, (str, bytes, Mapping)):
        try:
            components = tuple(number(x, -1, 1) for x in raw_vector)
        except TypeError:
            components = ()
        if len(components) == 3 and all(x is not None for x in components) and any(components):
            vec = components
    gaze = Gaze(target, vec)
    fatigue = Fatigue(flag(e.get("is_fatigued")), flag(e.get("is_distracted")),
                      confidence(e.get("eye_closed_prob")), confidence(e.get("yawn_prob")))

    if behaviors is None:
        events = Observation("missing")
    elif (not isinstance(behaviors, (tuple, list))
          or any(not isinstance(b, Mapping) or not isinstance(b.get("label"), str)
                 or not b["label"].strip() for b in behaviors)
          or (behavior_confidence is not None and confidence(behavior_confidence) is None)):
        events = Observation("invalid")
    else:
        events = Observation("valid", tuple(
            Behavior(b["label"], confidence(b.get("conf")), number(b.get("duration_sec"), 0))
            for b in behaviors), confidence(behavior_confidence))
    return FrameObservations(frame_id, float(timestamp),
                             group(head, pose, (pose.pitch, pose.yaw, pose.roll)),
                             group(eye, eyes, (eyes.ear, eyes.mar, eyes.blink_rate, eyes.perclos)),
                             group(eye, gaze, (gaze.target, gaze.vector)),
                             group(eye, fatigue, (fatigue.fatigued, fatigue.distracted,
                                                  fatigue.eye_closed_probability, fatigue.yawn_probability)),
                             events)
