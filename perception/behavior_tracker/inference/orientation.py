"""Associate upstream head/gaze observations and apply angular hysteresis."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .driver import head_matches_person
from .geometry import parse_box
from .rules import Evidence
from .types import Box, Person


def number(value) -> float | None:
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def head_face_box(head: Mapping | None) -> Box | None:
    if head and head.get("detected", True) and (bbox := head.get("face_bbox")) is not None:
        return parse_box(bbox)
    return None


def driver_head(head: Mapping | None, driver_id: int, people: dict[int, Person],
                minimum: float, *, cached: bool = False) -> tuple[Mapping, Box] | None:
    box = head_face_box(head)
    if box is not None and head_matches_person(box, driver_id, people, minimum, cached=cached):
        return head, box
    return None


@dataclass(frozen=True)
class Orientation:
    enabled: bool = True
    pitch_base: float = 0.0
    yaw_base: float = 0.0
    gaze_yaw_base: float = 0.0
    pitch_sign: int = 1
    yaw_sign: int = 1
    down_enter_deg: float = 22.0
    down_exit_deg: float = 15.0
    down_missing_sec: float = 0.75
    look_enter_deg: float = 25.0
    look_exit_deg: float = 17.0

    def __post_init__(self):
        if (self.pitch_sign not in (-1, 1) or self.yaw_sign not in (-1, 1)
                or any(number(getattr(self, axis)) is None
                       for axis in ("pitch_base", "yaw_base", "gaze_yaw_base"))
                or not 0 <= self.down_exit_deg < self.down_enter_deg <= 90
                or not math.isfinite(self.down_missing_sec) or self.down_missing_sec <= 0
                or not 0 <= self.look_exit_deg < self.look_enter_deg <= 90):
            raise ValueError("Invalid head_orientation configuration")

    def head_offsets(self, head: Mapping, profile: Mapping | None) -> tuple[float | None, float | None]:
        angles = head.get("euler_angles")
        if not isinstance(angles, Mapping):
            return None, None
        profile = profile or {}
        return (
            relative(number(angles.get("pitch")), profile.get("pitch_base"), self.pitch_base, self.pitch_sign),
            relative(number(angles.get("yaw")), profile.get("yaw_base"), self.yaw_base, self.yaw_sign),
        )

    def analyze(self, head: Mapping, box: Box, gaze: Mapping | None, profile: Mapping | None,
                confirmed: set[str], confidence: float) -> tuple[dict[str, Evidence], set[str], dict]:
        profile = profile or {}
        gaze_yaw = number(gaze.get("gaze_yaw_deg")) if gaze and gaze.get("valid", True) else None

        pitch_delta, yaw_delta = self.head_offsets(head, profile)
        if gaze_yaw is not None:
            yaw_delta = relative(gaze_yaw, profile.get("gaze_yaw_base"), self.gaze_yaw_base, 1)
            yaw_source = "gaze"
        else:
            yaw_source = "head_pose" if yaw_delta is not None else None
        observed, candidates = set(), {}
        if pitch_delta is not None:
            observed.add("head_down")
            threshold = self.down_exit_deg if "head_down" in confirmed else self.down_enter_deg
            if pitch_delta >= threshold:
                candidates["head_down"] = Evidence(confidence, box, ("head_pitch",))
        if yaw_delta is not None:
            observed.update(("look_left", "look_right"))
            for label, sign in (("look_right", 1), ("look_left", -1)):
                threshold = self.look_exit_deg if label in confirmed else self.look_enter_deg
                if sign * yaw_delta >= threshold:
                    candidates[label] = Evidence(confidence, box, (yaw_source,))
        return candidates, observed, {
            "pitch_delta_deg": pitch_delta, "yaw_delta_deg": yaw_delta, "yaw_source": yaw_source,
        }


def relative(angle: float | None, profile_base, default: float, sign: int) -> float | None:
    if angle is None:
        return None
    baseline = number(profile_base)
    if baseline is None:
        baseline = float(default)
    return sign * (((angle - baseline) + 180) % 360 - 180)
