"""匹配主驾人脸，并分别判断头姿偏移和视觉注意力。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .driver import head_matches_person
from .geometry import parse_box
from .rules import Evidence, GazeCoupling, gaze_is_valid, gaze_zone
from .types import Box, Person


def number(value: Any) -> float | None:
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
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
    gaze_pitch_base: float = 0.0
    pitch_sign: int = 1
    yaw_sign: int = 1
    down_enter_deg: float = 22.0
    down_exit_deg: float = 15.0
    down_missing_sec: float = 0.75
    look_enter_deg: float = 25.0
    look_exit_deg: float = 17.0
    auto_baseline: bool = False
    phone_down_margin_deg: float = 2.5

    def __post_init__(self) -> None:
        if (self.pitch_sign not in (-1, 1) or self.yaw_sign not in (-1, 1)
                or not isinstance(self.auto_baseline, bool)
                or any(number(getattr(self, axis)) is None
                       for axis in ("pitch_base", "yaw_base", "gaze_yaw_base", "gaze_pitch_base",
                                    "phone_down_margin_deg"))
                or not 0 <= self.phone_down_margin_deg <= 10
                or not 0 <= self.down_exit_deg < self.down_enter_deg <= 90
                or not math.isfinite(self.down_missing_sec) or self.down_missing_sec <= 0
                or not 0 <= self.look_exit_deg < self.look_enter_deg <= 90):
            raise ValueError("Invalid head_orientation configuration")

    def head_offsets(self, head: Mapping, profile: Any) -> tuple[float | None, float | None]:
        angles = head.get("euler_angles")
        if not isinstance(angles, Mapping):
            return None, None
        return (
            relative(number(angles.get("pitch")), profile_value(profile, "pitch_base"), self.pitch_base, self.pitch_sign),
            relative(number(angles.get("yaw")), profile_value(profile, "yaw_base"), self.yaw_base, self.yaw_sign),
        )

    def analyze(self, head: Mapping, box: Box, gaze: Mapping | None, profile: Any,
                confirmed: set[str], confidence: float,
                coupling: GazeCoupling = GazeCoupling(), *,
                phone_active: bool = False) -> tuple[dict[str, Evidence], set[str], dict]:
        """输出独立的头姿和视线事件，保留旧版朝向字段。"""
        eye = gaze or {}
        valid = gaze_is_valid(eye) and coupling.enabled
        zone = gaze_zone(eye) if valid else "unknown"
        head_pitch, head_yaw = self.head_offsets(head, profile)
        gaze_yaw = number(eye.get("gaze_yaw_rel_deg"))
        gaze_pitch = number(eye.get("gaze_pitch_rel_deg"))
        if gaze_yaw is None or (profile_value(profile, "gaze_yaw_base") is not None or self.gaze_yaw_base != 0.0):
            raw_gy = number(eye.get("gaze_yaw_deg"))
            if raw_gy is not None:
                gaze_yaw = relative(raw_gy, profile_value(profile, "gaze_yaw_base"),
                                    self.gaze_yaw_base, self.yaw_sign)
        if gaze_pitch is None or (profile_value(profile, "gaze_pitch_base") is not None or self.gaze_pitch_base != 0.0):
            pitch_down = number(eye.get("gaze_pitch_down_deg"))
            pitch_up = number(eye.get("gaze_pitch_deg"))
            if pitch_down is None and pitch_up is not None:
                pitch_down = -pitch_up
            if pitch_down is not None:
                gaze_pitch = relative(pitch_down, profile_value(profile, "gaze_pitch_base"), self.gaze_pitch_base, 1)

        enter_down = (max(self.down_exit_deg + 0.5, self.down_enter_deg - self.phone_down_margin_deg)
                      if phone_active else self.down_enter_deg)
        head_offset = ((head_pitch is not None and head_pitch >= enter_down)
                       or (head_yaw is not None and abs(head_yaw) >= self.look_enter_deg))
        away = valid and zone not in ("road_ahead", "unknown")
        perclos = number(eye.get("perclos"))
        drowsy = eye.get("eyes_closed") is True or (perclos is not None and perclos >= 0.25)
        quadrant = "normal"
        if away:
            quadrant = "coupled_head_eye" if head_offset else "stealth_eye_only"
        elif head_pitch is not None and head_pitch >= enter_down and drowsy:
            quadrant = "coupled_head_eye"
        elif valid and zone == "road_ahead" and head_offset:
            quadrant = "vor_head_only"
        has_custom_gaze_base = (profile_value(profile, "gaze_pitch_base") is not None or self.gaze_pitch_base != 0.0)
        looking_down = valid and (
            (gaze_pitch is not None and gaze_pitch >= coupling.gaze_down_deg)
            or (not has_custom_gaze_base and zone == "lap_phone_zone")
        )
        observed, candidates = set(), {}
        if head_pitch is not None:
            observed.add("head_down")
            threshold = self.down_exit_deg if "head_down" in confirmed else enter_down
            compensated = (coupling.vor_suppress_enabled and valid and zone == "road_ahead"
                           and self.down_exit_deg <= head_pitch < enter_down + 4)
            if head_pitch >= threshold and not compensated:
                reasons = ("head_pitch",)
                if drowsy:
                    reasons += ("drowsy_head_down",)
                elif eye.get("eyes_closed") is False and looking_down:
                    reasons += ("distracted_head_down",)
                candidates["head_down"] = Evidence(confidence, box, reasons)
        if head_yaw is not None:
            for side, sign in (("right", 1), ("left", -1)):
                label = f"head_turn_{side}"
                observed.add(label)
                threshold = self.look_exit_deg if label in confirmed else self.look_enter_deg
                if sign * head_yaw >= threshold:
                    candidates[label] = Evidence(confidence, box, ("head_yaw",))

        yaw_delta = gaze_yaw if valid and gaze_yaw is not None else head_yaw
        source = "gaze" if valid else "head_fallback"
        gaze_conf = number(eye.get("gaze_confidence"))
        if (valid and gaze_yaw is not None and head_yaw is not None and gaze_conf is not None
                and 0.25 <= gaze_conf < 0.55):
            # 保留视线主导，适度减少低置信预测的水平角抖动。
            correction = relative(head_yaw, gaze_yaw, 0.0, 1)
            yaw_delta = relative(gaze_yaw + (0.55 - gaze_conf) * correction, 0.0, 0.0, 1)
            source = "fused"
        yaw_source = ("gaze" if valid and gaze_yaw is not None else "head_pose") if yaw_delta is not None else None
        if coupling.compat_legacy_labels and yaw_delta is not None:
            observed.update(("look_left", "look_right"))
            if not (coupling.vor_suppress_enabled and valid and zone == "road_ahead"):
                for label, sign in (("look_right", 1), ("look_left", -1)):
                    threshold = self.look_exit_deg if label in confirmed else self.look_enter_deg
                    if sign * yaw_delta >= threshold:
                        reason = ("gaze_stealth" if head_yaw is not None and abs(head_yaw) < self.look_enter_deg
                                  else "gaze") if yaw_source == "gaze" else "head_pose"
                        candidates[label] = Evidence(confidence, box, (reason,))
        if valid:
            if gaze_pitch is not None or zone != "unknown":
                observed.add("gaze_down")
            if zone != "unknown":
                observed.add("gaze_off_road")
            if looking_down:
                candidates["gaze_down"] = Evidence(confidence, box, ("gaze_down",))
            if away:
                candidates["gaze_off_road"] = Evidence(confidence, box, (zone,))
        return candidates, observed, {
            "pitch_delta_deg": head_pitch, "yaw_delta_deg": yaw_delta, "yaw_source": yaw_source,
            "head_pitch_delta_deg": head_pitch, "head_yaw_delta_deg": head_yaw,
            "gaze_pitch_delta_deg": gaze_pitch, "gaze_yaw_delta_deg": gaze_yaw,
            "eye_in_head_yaw_deg": relative(gaze_yaw, head_yaw, 0.0, 1)
            if head_yaw is not None else number(eye.get("eye_in_head_yaw_deg")),
            "eye_in_head_pitch_deg": gaze_pitch - head_pitch
            if gaze_pitch is not None and head_pitch is not None else number(eye.get("eye_in_head_pitch_deg")),
            "gaze_zone": zone, "gaze_valid": valid, "attention_source": source,
            "attention_quadrant": quadrant,
        }


def profile_value(profile: Any, field: str) -> Any:
    return profile.get(field) if isinstance(profile, Mapping) else getattr(profile, field, None)


def relative(angle: float | None, profile_base: Any, default: float, sign: int) -> float | None:
    if angle is None:
        return None
    baseline = number(profile_base)
    if baseline is None:
        baseline = float(default)
    return sign * (((angle - baseline) + 180) % 360 - 180)
