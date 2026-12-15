"""复用主驾眼嘴状态，并用本帧手部和物体观测排除遮挡。"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .geometry import box_distance, parse_box
from .orientation import number, profile_value
from .rules import Evidence
from .types import Box, Detection


EYE_A = (33, 133, (160, 144), (159, 145), (158, 153))
EYE_B = (263, 362, (387, 373), (386, 374), (385, 380))
MOUTH = (78, 308, (82, 87), (13, 14), (312, 317))
OCCLUSION_REGIONS = ("left_eye", "right_eye", "mouth")
MOUTH_ACTIONS = ("drinking", "eating", "smoking")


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

    def __post_init__(self) -> None:
        if not (0 < self.eye_enter < self.eye_exit < 1 and 0 < self.yawn_exit < self.yawn_enter < 2):
            raise ValueError("Invalid face action thresholds")

    @staticmethod
    def occlusion(head: Mapping, hands: Sequence[np.ndarray], wrists: Sequence[np.ndarray],
                  objects: Sequence[Detection]) -> dict[str, bool]:
        """用主驾指尖和腕部以及口周目标框判断遮挡，独立于上一帧提示。"""
        rois = head.get("roi_bboxes") or {}
        points = [*wrists, *(point for hand in hands for point in hand[[0, 4, 8, 12, 16, 20]])]
        hint = dict.fromkeys(OCCLUSION_REGIONS, False)
        for region in OCCLUSION_REGIONS:
            if (roi := parse_box(rois.get(region))) is None:
                continue
            hint[region] = any(box_distance(point, roi) == 0 for point in points)
            if region == "mouth":
                hint[region] |= any(
                    item.label in ("cup", "bottle", "food", "cigarette")
                    and min(roi[2], item.bbox[2]) > max(roi[0], item.bbox[0])
                    and min(roi[3], item.bbox[3]) > max(roi[1], item.bbox[1])
                    for item in objects
                )
        return hint

    def analyze(self, head: Mapping, box: Box, hands: Sequence[np.ndarray], confirmed: set[str],
                confidence: float, profile: Any = None, *,
                eye_gaze: Mapping[str, Any] | None = None, objects: Sequence[Detection] = (),
                interactions: Mapping[str, Evidence] | None = None, wrists: Sequence[np.ndarray] = (),
                rubbed_eye: str | None = None,
                occlusion_hint: Mapping[str, bool] | None = None) -> tuple[dict[str, Evidence], set[str], dict]:
        """保留独立运行的几何回退；上游未知的开合状态保持未知。"""
        hint = dict(occlusion_hint) if occlusion_hint is not None else self.occlusion(head, hands, wrists, objects)
        interactions = interactions or {}
        if "eye_rubbing" in interactions:
            if rubbed_eye in ("left", "right"):
                hint[f"{rubbed_eye}_eye"] = True
            elif not (hint["left_eye"] or hint["right_eye"]):
                hint["left_eye"] = hint["right_eye"] = True
        hint["mouth"] |= any(label in interactions for label in MOUTH_ACTIONS)
        angles = head.get("euler_angles") or {}
        yaw = number(angles.get("yaw"))
        pitch = number(angles.get("pitch"))
        eye_pose_valid = (yaw is None or abs(yaw) <= 33) and (pitch is None or abs(pitch) <= 35)
        mouth_pose_valid = yaw is None or abs(yaw) <= 38
        tilted_drinking = "drinking" in interactions and pitch is not None and pitch <= -25
        eye_covered = hint["left_eye"] or hint["right_eye"]
        candidates, observed = {}, set()
        values = {"occlusion_hint": hint, "mouth_covered": hint["mouth"], "eyes_blocked": eye_covered or tilted_drinking,
                  "tilted_drinking": tilted_drinking}
        if eye_gaze is not None:
            left, right = (number(eye_gaze.get(f"ear_{side}")) for side in ("left", "right"))
            closed = eye_gaze.get("eyes_closed")
            mouth = number(eye_gaze.get("mar"))
        elif box[2] - box[0] >= 52:
            left, right = opening(head, EYE_B), opening(head, EYE_A)
            closed = None
            if left is not None and right is not None and eye_pose_valid:
                was_closed = "eyes_closed" in confirmed
                threshold = self.eye_exit if was_closed else self.eye_enter
                baseline = number(profile_value(profile, "ear_base"))
                if baseline is not None and 0.12 < baseline < 0.6:
                    threshold = min(threshold, baseline * (0.77 if was_closed else 0.64))
                closed = max(left, right) <= threshold
            mouth = opening(head, MOUTH)
        else:
            left = right = closed = mouth = None
        values.update(ear_left=left, ear_right=right, eyes_closed=None if values["eyes_blocked"] else closed,
                      mar=None if hint["mouth"] else mouth)
        if left is not None and right is not None and not eye_covered:
            values["eye_opening"] = max(left, right)
        if values["eyes_blocked"] or (eye_pose_valid and isinstance(closed, bool)):
            observed.add("eyes_closed")
            if eye_pose_valid and closed is True and not values["eyes_blocked"]:
                perclos = number((eye_gaze or {}).get("perclos"))
                fatigue = "head_down" in confirmed or perclos is not None and perclos >= 0.25
                reasons = ("both_eyes_closed", "fatigue_cue") if fatigue else ("both_eyes_closed",)
                candidates["eyes_closed"] = Evidence(confidence, box, reasons)
        if hint["mouth"] or (mouth_pose_valid and mouth is not None):
            observed.add("yawning")
            if not hint["mouth"]:
                values["mouth_opening"] = mouth
                if mouth >= (self.yawn_exit if "yawning" in confirmed else self.yawn_enter):
                    candidates["yawning"] = Evidence(confidence, box, ("mouth_open_sustained",))
        return candidates, observed, values
