"""Associate upstream head/gaze observations and apply angular hysteresis."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .geometry import box_distance, center, distance, mean_point, scale
from .rules import Evidence
from .types import Box, Person


def number(value) -> float | None:
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def driver_head(head: Mapping | None, driver_id: int, people: dict[int, Person],
                minimum: float, *, cached: bool = False) -> tuple[Mapping, Box] | None:
    if not head or not head.get("detected", True) or head.get("face_bbox") is None:
        return None
    try:
        box = tuple(float(value) for value in head["face_bbox"])
    except (ValueError, TypeError):
        return None
    if (len(box) != 4 or not all(map(math.isfinite, box))
            or not (box[0] < box[2] and box[1] < box[3])):
        return None
    person = people[driver_id]
    anchor = mean_point(person, (0, 1, 2, 3, 4), minimum)
    size = scale(person, minimum)
    face = center(box)
    if anchor is None or (cached and distance(anchor, face) > 0.48 * size):
        # Keep a fresh face when a deep nod hides the pose face points or the pose is cached.
        shoulders = mean_point(person, (5, 6), minimum)
        if len(people) != 1 or shoulders is None:
            return None
        x, y = face
        x1, y1, x2, y2 = person.bbox
        dx, dy = face - shoulders
        if x1 <= x <= x2 and y1 <= y <= y2 and abs(dx) <= 0.45 * size and -1.25 * size <= dy <= 0.15 * size:
            return head, box
        return None
    delta = distance(anchor, face)
    if box_distance(anchor, box) > 0.12 * size or delta > 0.48 * size:
        return None
    for track_id, other in people.items():
        if track_id == driver_id:
            continue
        other_anchor = mean_point(other, (0, 1, 2, 3, 4), minimum)
        if (other_anchor is not None and box_distance(other_anchor, box) <= 0.12 * size
                and distance(other_anchor, face) <= delta + 0.06 * size):
            return None
    return head, box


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
