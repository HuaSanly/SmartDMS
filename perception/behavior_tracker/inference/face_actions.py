"""Read eye and mouth opening from the matched MediaPipe face mesh."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .geometry import box_distance
from .orientation import number
from .rules import Evidence
from .types import Box


EYE_A = (33, 133, (160, 144), (159, 145), (158, 153))
EYE_B = (263, 362, (387, 373), (386, 374), (385, 380))
MOUTH = (78, 308, (82, 87), (13, 14), (312, 317))


def opening(head: Mapping, contour: tuple) -> float | None:
    points = head.get("landmarks_2d")
    if points is None:
        return None
    points = np.asarray(points)
    if points.shape != (478, 2):
        return None
    left, right, *pairs = contour
    axis = points[right] - points[left]
    width = float(np.linalg.norm(axis))
    if not np.isfinite(width) or width < 5:
        return None
    cross_axis = np.array((-axis[1], axis[0])) / width
    gaps = [(points[lower] - points[upper]) @ cross_axis for upper, lower in pairs]
    ratio = float(np.mean(np.abs(gaps))) / width
    return ratio if np.isfinite(ratio) else None


@dataclass(frozen=True)
class FaceActions:
    eye_enter: float = 0.17
    eye_exit: float = 0.21
    yawn_enter: float = 0.50
    yawn_exit: float = 0.38

    def __post_init__(self):
        if not (0 < self.eye_enter < self.eye_exit < 1 and 0 < self.yawn_exit < self.yawn_enter < 2):
            raise ValueError("Invalid face action thresholds")

    def analyze(self, head: Mapping, box: Box, hands: list[np.ndarray], confirmed: set[str],
                confidence: float, profile: Mapping | None = None) -> tuple[dict[str, Evidence], set[str], dict]:
        if box[2] - box[0] < 52:
            return {}, set(), {}
        angles = head.get("euler_angles") or {}
        yaw = number(angles.get("yaw"))
        pitch = number(angles.get("pitch"))
        candidates, observed, values = {}, set(), {}
        first, second = opening(head, EYE_A), opening(head, EYE_B)
        if (first is not None and second is not None and (yaw is None or abs(yaw) <= 33)
                and (pitch is None or abs(pitch) <= 35)):
            ear = max(first, second)
            values["eye_opening"] = ear
            observed.add("eyes_closed")
            closed = "eyes_closed" in confirmed
            threshold = self.eye_exit if closed else self.eye_enter
            baseline = number((profile or {}).get("ear_base"))
            if baseline is not None and 0.12 < baseline < 0.6:
                threshold = min(threshold, baseline * (0.77 if closed else 0.64))
            if ear <= threshold:
                candidates["eyes_closed"] = Evidence(confidence, box, ("both_eyes_closed",))
        mouth = opening(head, MOUTH)
        mouth_box = (head.get("roi_bboxes") or {}).get("mouth")
        covered = mouth_box is not None and any(
            sum(box_distance(point, mouth_box) == 0 for point in hand[[4, 8, 12, 16, 20]]) >= 2
            for hand in hands
        )
        if mouth is not None and not covered and (yaw is None or abs(yaw) <= 38):
            values["mouth_opening"] = mouth
            observed.add("yawning")
            if mouth >= (self.yawn_exit if "yawning" in confirmed else self.yawn_enter):
                candidates["yawning"] = Evidence(confidence, box, ("mouth_open_sustained",))
        if covered:
            values["mouth_covered"] = True
        return candidates, observed, values
