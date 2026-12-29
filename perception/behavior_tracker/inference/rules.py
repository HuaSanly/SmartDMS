from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from math import acos, degrees, isfinite
from typing import Any

import numpy as np

from .driver import displacement
from .geometry import (Segment, box_distance, center, distance, mean_point, parse_box, point_segment,
                       scale, segment_distance, torso, union)
from .hands import driver_hands, phone_contacts
from .types import Box, Detection, Person


@dataclass(frozen=True)
class Evidence:
    conf: float
    bbox: Box
    reasons: tuple[str, ...] = ()
    hand_side: str | None = None


def _hand_side_from_index(index: int) -> str | None:
    if index == 9:
        return "left"
    if index == 10:
        return "right"
    return None


def _hand_side_from_point(point: np.ndarray, motion: Motion, minimum: float) -> str | None:
    """结合姿态双肩/双耳像素顺序推断解剖学左右手，兼容正像与镜像画面。"""
    for left_idx, right_idx in ((5, 6), (3, 4)):
        left_pt = motion.person.point(left_idx, minimum)
        right_pt = motion.person.point(right_idx, minimum)
        if left_pt is not None and right_pt is not None and abs(float(left_pt[0] - right_pt[0])) >= 8.0:
            return "left" if abs(float(point[0] - left_pt[0])) < abs(float(point[0] - right_pt[0])) else "right"
    ref_x = None
    if motion.head is not None:
        ref_x = float(motion.head[0])
    elif motion.shoulders is not None:
        ref_x = float(motion.shoulders[0])
    if ref_x is None:
        return None
    # 默认面向主驾的非镜像摄像头：画面右侧 (+x) 为主驾左手，画面左侧 (-x) 为主驾右手。
    return "left" if float(point[0]) >= ref_x else "right"


MIRROR_GLANCE_ZONES = frozenset(("left_mirror", "right_mirror", "rearview_mirror", "instrument_cluster"))


@dataclass(frozen=True)
class GazeCoupling:
    """配置视觉联动的角度和确认时间。"""

    enabled: bool = True
    vor_suppress_enabled: bool = True
    compat_legacy_labels: bool = True
    gaze_down_deg: float = 22.0
    phone_align_deg: float = 18.0
    phone_suppress_deg: float = 32.0
    phone_gaze_confirm_sec: float = 0.45
    phone_gaze_occlusion_sec: float = 0.75
    interference_gaze_confirm_sec: float = 0.16
    mirror_glance_exempt_sec: float = 2.0
    off_road_confirm_sec: float = 1.0
    phone_suppress_on_road: bool = True

    def __post_init__(self) -> None:
        durations = (self.phone_gaze_confirm_sec, self.phone_gaze_occlusion_sec, self.interference_gaze_confirm_sec,
                     self.mirror_glance_exempt_sec, self.off_road_confirm_sec)
        if not (
            all(isinstance(flag, bool) for flag in (self.enabled, self.vor_suppress_enabled,
                                                    self.compat_legacy_labels, self.phone_suppress_on_road))
            and 0 < self.gaze_down_deg <= 90
            and 0 < self.phone_align_deg < self.phone_suppress_deg <= 180
            and all(isfinite(value) and value >= 0 for value in durations)
            and self.mirror_glance_exempt_sec >= self.off_road_confirm_sec
        ):
            raise ValueError("behavior_tracker.gaze_coupling 中的开关、角度或时间参数无效")


def gaze_is_valid(gaze: Mapping[str, Any] | None) -> bool:
    """优先使用新门控字段，同时接受旧版视线调用方。"""
    return bool(gaze and gaze.get(
        "gaze_valid", gaze.get("valid", True) and gaze.get("gaze_yaw_deg") is not None,
    ) is True)


def gaze_zone(gaze: Mapping[str, Any] | None) -> str:
    if gaze_is_valid(gaze):
        return gaze.get("gaze_target") or gaze.get("gaze_zone") or "unknown"
    return "unknown"


def gaze_context(gaze: Mapping[str, Any] | None, *, on_object: bool = False) -> str:
    """将视线状态转换为伴随行为的上下文。"""
    if gaze_is_valid(gaze):
        if on_object:
            return "on_object"
        zone = gaze_zone(gaze)
        if zone != "unknown":
            return "on_road" if zone == "road_ahead" else "off_road"
    if gaze and gaze.get("eyes_closed") is True:
        return "eyes_closed"
    return "unknown"


def gaze_object_alignment(
    gaze_origin_2d: Any, gaze_vector_3d: Any, bbox: Box, size: float, *, phone_align_deg: float = 18.0,
) -> dict[str, Any]:
    """计算前向投影射线与目标框的中心夹角及最短距离。"""
    invalid = {"aligned": False, "angle_deg": None, "distance_px": None, "distance_norm": None, "score": 0.0}
    box = parse_box(bbox)
    try:
        origin, vector = np.asarray(gaze_origin_2d, dtype=float), np.asarray(gaze_vector_3d, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return invalid
    if (box is None or origin.shape != (2,) or vector.shape != (3,)
            or not np.isfinite(origin).all() or not np.isfinite(vector).all() or not isfinite(size) or size <= 0):
        return invalid
    delta = center(box) - origin
    direction = vector[:2]
    length = np.linalg.norm(direction)
    target_distance = np.linalg.norm(delta)
    if length <= 1e-6 or target_distance <= 1e-6:
        return invalid
    direction = direction / length
    projection = float(direction @ delta)
    cosine = float(np.clip(projection / target_distance, -1, 1))
    angle = degrees(acos(cosine))
    x1, y1, x2, y2 = box
    corners = np.array(((x1, y1), (x2, y1), (x2, y2), (x1, y2)))
    # 超过所有角点的最大投影后，沿射线继续移动只会增大距离。
    end = origin + max(0.0, float(np.max((corners - origin) @ direction))) * direction
    gap = min(box_distance(origin, box),
              *(segment_distance((origin, end), (corners[i - 1], corners[i])) for i in range(4)))
    return {
        "aligned": projection > 0 and angle <= phone_align_deg,
        "angle_deg": angle, "distance_px": gap, "distance_norm": gap / size,
        "score": max(0.0, cosine) / (1 + gap / size),
    }


@dataclass
class Motion:
    now: float
    person: Person
    wrists: dict[int, np.ndarray]
    mouth: np.ndarray | None
    head: np.ndarray | None
    shoulders: np.ndarray | None


@dataclass
class Protection:
    torso: Box | None
    head: tuple[np.ndarray, float] | None
    arms: list[Segment]
    arm_radius: float

    def zones(self, point: np.ndarray) -> tuple[bool, bool, bool]:
        face = self.head is not None and distance(point, self.head[0]) <= self.head[1]
        body = self.torso is not None and box_distance(point, self.torso) <= 0
        arm = any(point_segment(point, segment) <= self.arm_radius for segment in self.arms)
        return face, body, arm

    def intersects(self, segment: Segment) -> bool:
        if self.head and point_segment(self.head[0], segment) <= self.head[1]:
            return True
        if any(segment_distance(segment, arm) <= self.arm_radius for arm in self.arms):
            return True
        if self.torso is None:
            return False
        if any(box_distance(point, self.torso) == 0 for point in segment):
            return True
        x1, y1, x2, y2 = self.torso
        corners = np.array(((x1, y1), (x2, y1), (x2, y2), (x1, y2)))
        return any(segment_distance(segment, (corners[i - 1], corners[i])) <= 1e-6
                   for i in range(4))


def arms(person: Person, minimum: float, *, forearms_only: bool = False) -> list[Segment]:
    indices = ((7, 9), (8, 10)) if forearms_only else ((5, 7), (7, 9), (6, 8), (8, 10))
    points = [(person.point(i, minimum), person.point(j, minimum)) for i, j in indices]
    return [(start, end) for start, end in points if start is not None and end is not None]


def protection_for(person: Person, minimum: float, size: float) -> Protection:
    head = mean_point(person, (0, 1, 2, 3, 4), minimum)
    shoulders = [p for i in (5, 6) if (p := person.point(i, minimum)) is not None]
    hips = [p for i in (11, 12) if (p := person.point(i, minimum)) is not None]
    chest = None
    if shoulders:
        anchors = np.array(shoulders + (hips or [np.mean(shoulders, axis=0) + (0, 0.85 * size)]))
        x1, y1 = anchors.min(axis=0) - (0.14 * size, 0.12 * size)
        x2, y2 = anchors.max(axis=0) + (0.14 * size, 0.13 * size)
        chest = (x1, y1, x2, y2)
    return Protection(chest, None if head is None else (head, 0.32 * size),
                      arms(person, minimum), 0.13 * size)


class Rules:
    def __init__(self, minimum: float, interference: str, filter_driver: bool = True,
                 *, phone_use_front: bool = False, gaze_coupling: GazeCoupling = GazeCoupling(),
                 drink_require_lift: bool = True, loose_mouth_objects: bool = False):
        self.minimum = minimum
        self.interference = interference
        self.filter_driver = filter_driver
        self.phone_use_front = phone_use_front
        self.gaze_coupling = gaze_coupling
        self.drink_require_lift = drink_require_lift
        self.loose_mouth_objects = loose_mouth_objects
        self.gaze_alignment: list[dict[str, Any]] = []
        self.rubbed_eye: str | None = None
        self.rubbed_hand: str | None = None
        self.history: deque[Motion] = deque()
        self.passengers: dict[tuple[int, int], tuple[float, np.ndarray, bool, bool]] = {}
        self.entries: dict[int, deque[float]] = {}
        self.face_entries: dict[int, deque[float]] = {}
        self.contact: dict[tuple[int, str], tuple[float, float]] = {}
        self.coupled_at: dict[int, float] = {}
        self.opponents: dict[int, tuple[float, Person]] = {}
        self.reaches: dict[tuple[int, str], deque[float]] = {}
        self.shoves: dict[int, float] = {}
        self.raised: dict[int, tuple[float, np.ndarray]] = {}
        self.mouth_dwell: dict[int, tuple[float, float, np.ndarray]] = {}
        self.protection: Protection | None = None
        self.links: list[tuple[np.ndarray, np.ndarray]] = []
        self.intrusions: list[Segment] = []

    def analyze(
        self, driver_id: int, people: dict[int, Person], objects: list[Detection],
        object_classes: frozenset[str], now: float, head: Mapping | None,
        hands: list[np.ndarray] | None = None, *,
        phone_head_offsets: tuple[float | None, float | None] = (None, None),
        eye_gaze: Mapping[str, Any] | None = None,
        occlusion_hint: Mapping[str, bool] | None = None,
    ) -> tuple[dict[str, Evidence], set[str]]:
        driver = people[driver_id]
        size = scale(driver, self.minimum)
        self.links, self.intrusions = [], []
        self.gaze_alignment = []
        self.rubbed_eye = None
        self.rubbed_hand = None
        eye = eye_gaze if self.gaze_coupling.enabled else None
        gaze = eye
        if eye and occlusion_hint and (occlusion_hint.get("left_eye") or occlusion_hint.get("right_eye")):
            gaze = {**eye, "gaze_valid": False, "eyes_closed": None}
        self.protection = protection_for(driver, self.minimum, size)
        wrists = {i: p for i in (9, 10) if (p := driver.point(i, self.minimum)) is not None}
        ears = [p for i in (3, 4) if (p := driver.point(i, self.minimum)) is not None]
        if len(ears) < 2 and head and (face_box := head.get("face_bbox")) is not None:
            points = np.asarray(head.get("landmarks_2d"))
            if points.shape == (478, 2):
                for edge in points[[234, 454]]:
                    if (len(ears) < 2 and np.isfinite(edge).all() and box_distance(edge, face_box) == 0
                            and all(distance(edge, ear) >= 0.23 * size for ear in ears)):
                        ears.append(edge)
        eyes = {i: p for i in (1, 2) if (p := driver.point(i, self.minimum)) is not None}
        owned = driver_hands(hands, driver_id, people, self.minimum) if hands else []
        refined = {}
        hand_sides: dict[int, str] = {}
        for hand_i, hand in enumerate(owned):
            available = [i for i in (9, 10) if i not in refined]
            if not available:
                break
            anchors = [(i, wrists.get(i, driver.point(i - 4, self.minimum))) for i in available]
            anchors = [(i, point) for i, point in anchors if point is not None]
            index = (min(anchors, key=lambda pair: distance(pair[1], hand[0]))[0]
                     if anchors else available[0])
            wrists.setdefault(index, hand[0])
            refined[index] = tuple(hand[[0, 4, 5, 8, 9, 12, 13, 16, 17, 20]])
            side = _hand_side_from_index(index)
            if side is not None:
                hand_sides[hand_i] = side
        soft_wrists = {
            i: p for i in (9, 10)
            if i not in wrists and (p := driver.point(i, min(self.minimum, 0.14))) is not None
        }
        nose = driver.point(0, self.minimum)
        face = mean_point(driver, (0, 1, 2), self.minimum)
        shoulders = mean_point(driver, (5, 6), self.minimum)
        neutral = mean_point(driver, (1, 2, 3, 4), self.minimum)
        mouth = None if nose is None else nose + np.array((0, 0.12 * size))
        if nose is not None and neutral is not None:
            mouth = nose + np.clip(nose - neutral, -0.16 * size, 0.2 * size) * 0.75
            mouth[1] = max(mouth[1], nose[1] + size * 0.07)
        if head and head.get("detected", True) and face is not None:
            face_bbox = head.get("face_bbox")
            if face_bbox is not None and box_distance(face, face_bbox) <= 0.12 * size:
                rois = head.get("roi_bboxes") or {}
                if rois.get("mouth") is not None:
                    mouth = center(rois["mouth"])
                # The pose and face models can label opposite sides on mirrored input.
                eye_centers = [center(rois[key]) for key in ("left_eye", "right_eye") if rois.get(key) is not None]
                if eye_centers and eyes:
                    eyes = {i: min(eye_centers, key=lambda p: distance(p, point)) for i, point in eyes.items()}
        motion = Motion(now, driver, wrists, mouth, face, shoulders)
        self.history.append(motion)
        while self.history and now - self.history[0].now > 2.4:
            self.history.popleft()

        observed = {"driver_interference"}
        evidence: dict[str, Evidence] = {}
        class_behaviors = {"phone": ("phone_call", "phone_use"), "cigarette": ("smoking",),
                           "cup": ("drinking",), "bottle": ("drinking",), "food": ("eating",)}
        if wrists or soft_wrists or (self.loose_mouth_objects and mouth is not None):
            if mouth is not None:
                observed.update(label for item in object_classes if item != "phone"
                                for label in class_behaviors[item])
            self.object_interactions(evidence, driver_id, people, objects, motion, size, refined,
                                     gaze=gaze, head=head, extra_wrists=soft_wrists)
        if "phone" in object_classes:
            active_mouth_boxes = [
                ev.bbox for key in ("smoking", "drinking", "eating")
                if (ev := evidence.get(key)) is not None
            ]
            phones = [
                item for item in objects
                if item.label == "phone"
                and not any(
                    distance(center(item.bbox), center(mbox)) <= 0.24 * size
                    or box_distance(center(item.bbox), mbox) <= 0.08 * size
                    for mbox in active_mouth_boxes
                )
            ]
            if owned or (wrists and (len(ears) == 2 or (len(wrists) == 2 and not phones))):
                observed.update(("phone_call", "phone_use"))
            elif self.phone_use_front and face is not None and shoulders is not None:
                observed.add("phone_use")
            self.phone_interactions(evidence, driver_id, people, phones, motion, ears, size, owned,
                                    allow_pose=True, head_offsets=phone_head_offsets, gaze=gaze,
                                    extra_wrists=soft_wrists, hand_sides=hand_sides)
        if wrists and eyes:
            observed.add("eye_rubbing")
            eye_index = self.rubbing(motion, eyes, size)
            if eye_index is not None:
                rois = (head or {}).get("roi_bboxes") or {}
                sides = {side: center(rois[f"{side}_eye"]) for side in ("left", "right")
                         if rois.get(f"{side}_eye") is not None}
                self.rubbed_eye = (min(sides, key=lambda side: distance(sides[side], eyes[eye_index]))
                                   if sides else ("left" if eye_index == 1 else "right"))
                reasons = []
                eye = eye or {}
                if eye.get(f"{self.rubbed_eye}_eye_closed") is True or eye.get("eyes_closed") is True:
                    reasons.append("eye_closure_cue")
                if (eye.get("perclos") or 0.0) >= 0.25:
                    reasons.append("fatigue_cue")
                score = min(driver.conf, 0.8) + 0.06 * len(reasons)
                rub_side = self.rubbed_hand or self.rubbed_eye
                self.keep(evidence, "eye_rubbing", Evidence(min(1.0, score), driver.bbox, tuple(reasons), rub_side))
        if "gaze_on_phone" in getattr(evidence.get("phone_use"), "reasons", ()):
            evidence.pop("phone_call", None)
        elif "phone_call" in evidence:
            evidence.pop("phone_use", None)
        evidence.update(self.check_interference(driver_id, people, motion, size, gaze=gaze))
        if self.protection.head is None and self.protection.torso is None and not self.protection.arms:
            observed.discard("driver_interference")
        if any(not any(person.point(index, self.minimum) is not None for index in (7, 8, 9, 10))
               for track_id, person in people.items() if track_id != driver_id):
            observed.discard("driver_interference")
        if self.interference == "full" and "driver_interference" in observed:
            observed.update(("possible_shove", "possible_fight"))
        return evidence, observed | evidence.keys()

    @staticmethod
    def keep(evidence: dict[str, Evidence], label: str, result: Evidence) -> None:
        if label not in evidence or evidence[label].conf < result.conf:
            evidence[label] = result

    def align_target(self, gaze: Mapping[str, Any] | None, label: str, box: Box, size: float) -> dict[str, Any]:
        if not gaze_is_valid(gaze):
            return {}
        result = gaze_object_alignment(gaze.get("gaze_origin_2d"), gaze.get("gaze_vector_3d"), box, size,
                                       phone_align_deg=self.gaze_coupling.phone_align_deg)
        self.gaze_alignment.append({"label": label, "bbox": box, **result})
        return result

    def grasp_points(self, person: Person, index: int, wrist: np.ndarray,
                     size: float) -> tuple[np.ndarray, ...]:
        elbow = person.point(index - 2, self.minimum)
        if elbow is None:
            return (wrist,)
        direction = wrist - elbow
        length = np.linalg.norm(direction)
        if length < 0.1 * size:
            return (wrist,)
        # COCO pose puts the joint at the wrist. A small object may be in the fingers.
        return (wrist, wrist + direction * min(0.24 * size / length, 0.75))

    def other_hand_points(self, driver_id: int, people: dict[int, Person]):
        for track_id, person in people.items():
            if track_id == driver_id:
                continue
            other_size = scale(person, self.minimum)
            for index in (9, 10):
                wrist = person.point(index, self.minimum)
                if wrist is not None:
                    yield from ((point, other_size) for point in self.grasp_points(person, index, wrist, other_size))

    def other_mouth_points(self, driver_id: int, people: dict[int, Person]) -> list[tuple[np.ndarray, float]]:
        mouths: list[tuple[np.ndarray, float]] = []
        for track_id, person in people.items():
            if track_id == driver_id:
                continue
            other_size = scale(person, self.minimum)
            nose = person.point(0, self.minimum)
            if nose is not None:
                neutral = mean_point(person, (1, 2, 3, 4), self.minimum)
                om = nose + np.array((0.0, 0.12 * other_size))
                if neutral is not None:
                    om = nose + np.clip(nose - neutral, -0.16 * other_size, 0.2 * other_size) * 0.75
                    om[1] = max(om[1], nose[1] + other_size * 0.07)
                mouths.append((om, other_size))
            elif (face := mean_point(person, (0, 1, 2, 3, 4), self.minimum)) is not None:
                mouths.append((face, other_size))
        return mouths

    def _phone_belongs_to_other(self, item: Detection, driver_id: int, people: dict[int, Person],
                                motion: Motion, ears: list[np.ndarray], size: float,
                                other_hands: list[tuple[np.ndarray, float]],
                                driver_grip_dist: float | None = None) -> bool:
        if not self.filter_driver or len(people) <= 1:
            return False
        phone = center(item.bbox)
        driver_ear_dist = min((box_distance(ear, item.bbox) for ear in ears), default=float("inf"))
        if motion.head is not None:
            driver_ear_dist = min(driver_ear_dist, box_distance(motion.head, item.bbox))
        driver_mid = mean_point(motion.person, (0, 1, 2, 5, 6), self.minimum)
        for track_id, other in people.items():
            if track_id == driver_id:
                continue
            osize = scale(other, self.minimum)
            other_ears = [p for i in (0, 1, 2, 3, 4) if (p := other.point(i, self.minimum)) is not None]
            if other_ears:
                min_oe = min(box_distance(p, item.bbox) for p in other_ears)
                if min_oe <= 0.32 * osize and min_oe + 0.04 * size < driver_ear_dist:
                    return True
            if driver_mid is not None and (omid := mean_point(other, (0, 1, 2, 5, 6), self.minimum)) is not None:
                if (box_distance(phone, other.bbox) <= 0.05 * osize
                        and abs(phone[0] - omid[0]) + 0.08 * size < abs(phone[0] - driver_mid[0])
                        and (driver_grip_dist is None or any(
                            box_distance(oh, item.bbox) <= 0.12 * hs and distance(oh, phone) <= driver_grip_dist + 0.05 * size
                            for oh, hs in other_hands
                        ))):
                    return True
        if driver_grip_dist is None and any(
            box_distance(oh, item.bbox) <= 0.08 * osize and distance(oh, phone) <= 0.34 * osize
            for oh, osize in other_hands
        ):
            return True
        return False

    def phone_interactions(
        self, evidence: dict[str, Evidence], driver_id: int, people: dict[int, Person],
        phones: list[Detection], motion: Motion, ears: list[np.ndarray], size: float, hands: list[np.ndarray],
        *, allow_pose: bool, head_offsets: tuple[float | None, float | None], gaze: Mapping[str, Any] | None = None,
        extra_wrists: Mapping[int, np.ndarray] | None = None,
        hand_sides: Mapping[int, str] | None = None,
    ) -> None:
        reference = np.mean(ears, axis=0) if ears else motion.head
        face_x = (motion.head if motion.head is not None else center(motion.person.bbox))[0]
        other_hands = (list(self.other_hand_points(driver_id, people))
                       if self.filter_driver and (allow_pose or self.phone_use_front or gaze_is_valid(gaze)) else [])
        context = gaze_context(gaze)
        all_wrists = {**(extra_wrists or {}), **motion.wrists}
        hand_sides = hand_sides or {}
        for item in phones:
            x1, y1, x2, y2 = item.bbox
            width, height = x2 - x1, y2 - y1
            if max(width, height) > 0.90 * size:
                continue
            phone = center(item.bbox)
            near_ear = any(abs(phone[0] - face_x) >= 0.10 * size
                           and box_distance(ear, item.bbox) <= 0.30 * size
                           and distance(ear, phone) <= 0.65 * size
                           and ear[1] - 0.28 * size <= phone[1] <= ear[1] + 0.38 * size for ear in ears)
            front, directed = (self.phone_use_position(item, motion, size, head_offsets)
                               if self.phone_use_front else (False, False))
            alignment = self.align_target(gaze, item.label, item.bbox, size)
            gaze_on_phone = bool(alignment.get("aligned"))
            label = "phone_call" if near_ear and not gaze_on_phone else "phone_use"
            in_use_position = near_ear or front or directed or (
                reference is not None and not self.phone_use_front and phone[1] >= reference[1] + 0.14 * size
            )
            if in_use_position:
                contact_pairs: list[tuple[np.ndarray, str | None]] = []
                for hand_i, hand in enumerate(hands):
                    tips = phone_contacts(hand, item.bbox, size)
                    if len(tips) >= 2:
                        side = hand_sides.get(hand_i) or _hand_side_from_point(hand[0], motion, self.minimum)
                        contact_pairs.extend((tip, side) for tip in tips)
                if contact_pairs:
                    grip, grip_side = min(contact_pairs, key=lambda pair: distance(pair[0], phone))
                    if self._phone_belongs_to_other(item, driver_id, people, motion, ears, size, other_hands,
                                                    driver_grip_dist=distance(grip, phone)):
                        continue
                    signal = self.phone_evidence(
                        label, item, motion.person.conf, directed, grip_conf=1.0,
                        gaze_on_phone=gaze_on_phone, context=context,
                        hand_side=grip_side or _hand_side_from_point(phone, motion, self.minimum),
                    )
                    self.keep(evidence, label, signal)
                    self.links.append((grip, phone))
                    continue
            pose_grip = False
            if in_use_position and allow_pose:
                for index, wrist in all_wrists.items():
                    grip = min(self.grasp_points(motion.person, index, wrist, size),
                               key=lambda point: (box_distance(point, item.bbox), distance(point, phone)))
                    error = box_distance(grip, item.bbox) / size
                    if error > (0.09 if near_ear else 0.15) or distance(wrist, phone) > 0.48 * size:
                        continue
                    if self._phone_belongs_to_other(item, driver_id, people, motion, ears, size, other_hands,
                                                    driver_grip_dist=distance(grip, phone)):
                        continue
                    if any(box_distance(other, item.bbox) / other_size <= error + 0.06
                           and distance(other, phone) / other_size <= distance(grip, phone) / size + 0.09
                           for other, other_size in other_hands):
                        continue
                    kpt_conf = float(motion.person.keypoints[index, 2])
                    grip_conf = kpt_conf if kpt_conf >= self.minimum else 0.72
                    signal = self.phone_evidence(
                        label, item, motion.person.conf, directed,
                        grip_conf=grip_conf, gaze_on_phone=gaze_on_phone, context=context,
                        hand_side=_hand_side_from_index(index) or _hand_side_from_point(phone, motion, self.minimum),
                    )
                    self.keep(evidence, label, signal)
                    self.links.append((grip, phone))
                    pose_grip = True
            upright = width >= 0.035 * size and height >= 0.075 * size and width <= 2.45 * height
            plausible_gaze_target = (gaze_on_phone and box_distance(phone, motion.person.bbox) <= 0.18 * size
                                     and (motion.shoulders is None or phone[1] <= motion.shoulders[1] + 1.05 * size))
            if not pose_grip and (plausible_gaze_target or upright and (front or directed)):
                if self._phone_belongs_to_other(item, driver_id, people, motion, ears, size, other_hands):
                    continue
                angle = alignment.get("angle_deg")
                if (self.gaze_coupling.phone_suppress_on_road and context == "on_road" and angle is not None
                        and angle >= self.gaze_coupling.phone_suppress_deg):
                    continue
                if any(box_distance(other, item.bbox) <= 0.10 * other_size
                       and distance(other, phone) <= 0.36 * other_size for other, other_size in other_hands):
                    continue
                if self.filter_driver and motion.shoulders is not None and any(
                    track_id != driver_id and box_distance(phone, person.bbox) == 0
                    and (other_shoulders := mean_point(person, (5, 6), self.minimum)) is not None
                    and abs(phone[0] - other_shoulders[0]) + 0.10 * size < abs(phone[0] - motion.shoulders[0])
                    for track_id, person in people.items()
                ):
                    continue
                signal = self.phone_evidence(
                    "phone_use", item, motion.person.conf, directed, grip_conf=None,
                    gaze_on_phone=plausible_gaze_target, context=context,
                    hand_side=_hand_side_from_point(phone, motion, self.minimum),
                )
                self.keep(evidence, "phone_use", signal)

    def phone_evidence(self, label: str, item: Detection, person_conf: float, directed: bool,
                       *, grip_conf: float | None, gaze_on_phone: bool = False, context: str = "unknown",
                       hand_side: str | None = None) -> Evidence:
        if gaze_on_phone:
            score = min(1.0, 0.73 + 0.18 * item.conf + 0.12 + 0.08 * (grip_conf or 0.0), person_conf)
            return Evidence(score, item.bbox, ("gaze_on_phone",), hand_side)
        if label == "phone_call" or not self.phone_use_front:
            reasons = (f"gaze_{context}",) if context in ("on_road", "off_road") else ()
            return Evidence(min(item.conf, person_conf, 1.0 if grip_conf is None else grip_conf),
                            item.bbox, reasons, hand_side)
        grip = 0.0 if grip_conf is None else 0.08 * grip_conf
        score = (0.73 + 0.18 * item.conf if directed else 0.46 + 0.24 * item.conf) + grip
        reason = "head_oriented_toward_phone" if directed else "phone_in_driver_front_zone"
        return Evidence(min(score, person_conf), item.bbox, (reason,), hand_side)

    @staticmethod
    def phone_use_position(item: Detection, motion: Motion, size: float,
                           head_offsets: tuple[float | None, float | None]) -> tuple[bool, bool]:
        if item.conf < 0.15 or motion.head is None or motion.shoulders is None or motion.mouth is None:
            return False, False
        phone = center(item.bbox)
        if box_distance(phone, motion.person.bbox) > 0.16 * size or phone[1] > motion.shoulders[1] + 1.05 * size:
            return False, False
        front_x = (motion.head[0] + motion.shoulders[0]) / 2
        below_mouth = abs(phone[0] - front_x) <= 0.55 * size and phone[1] >= motion.mouth[1] + 0.06 * size
        offset = (phone[0] - motion.head[0]) / size
        close_to_face = abs(offset) <= 0.26 and phone[1] >= motion.head[1] + 0.06 * size
        pitch, image_yaw = head_offsets
        # Positive raw head yaw points toward the left side of the image.
        directed = (pitch is not None and image_yaw is not None and pitch >= 2 and abs(image_yaw) >= 8
                    and 0.15 <= abs(offset) <= 0.92 and offset * image_yaw < 0
                    and phone[1] >= motion.mouth[1] + 0.02 * size)
        return below_mouth or close_to_face, directed

    def object_interactions(
        self, evidence: dict[str, Evidence], driver_id: int, people: dict[int, Person],
        objects: list[Detection], motion: Motion, size: float, refined: dict[int, tuple[np.ndarray, ...]],
        *, gaze: Mapping[str, Any] | None = None, head: Mapping | None = None,
        extra_wrists: Mapping[int, np.ndarray] | None = None,
    ) -> None:
        all_wrists = {**(extra_wrists or {}), **motion.wrists}
        grasps = {index: refined.get(index) or self.grasp_points(motion.person, index, wrist, size)
                  for index, wrist in all_wrists.items()}
        other_hands = list(self.other_hand_points(driver_id, people)) if self.filter_driver else []
        other_mouths = self.other_mouth_points(driver_id, people) if self.filter_driver else []
        low_hands_count = sum(
            1 for wrist in motion.wrists.values()
            if motion.mouth is not None and distance(wrist, motion.mouth) > 0.72 * size
        )
        raw_pitch = None
        if head and isinstance(head.get("euler_angles"), Mapping):
            try:
                raw_pitch = float(head["euler_angles"].get("pitch"))
            except (TypeError, ValueError):
                raw_pitch = None
        held_drinks = {}
        active_dwell = {}
        for item in objects:
            if item.label == "phone":
                continue
            item_center = center(item.bbox)
            mouth_only = False
            if grasps:
                index, grasp = min(
                    ((index, point) for index, points in grasps.items() for point in points),
                    key=lambda row: (box_distance(row[1], item.bbox), distance(row[1], item_center)),
                )
                wrist = all_wrists[index]
                held = box_distance(grasp, item.bbox) / size
            else:
                index, grasp, wrist, held = -1, item_center, item_center, float("inf")
            reach = 0.34 if item.label == "cigarette" else (0.40 if item.label in ("cup", "bottle") else 0.38)
            if held > reach or distance(wrist, item_center) > (reach + 0.50) * size:
                if not (
                    self.loose_mouth_objects and motion.mouth is not None
                    and item.label in ("cup", "bottle", "food")
                    and low_hands_count < 2
                    and box_distance(motion.mouth, item.bbox) / size <= 0.24
                    and abs(item_center[0] - motion.mouth[0]) <= 0.38 * size
                    and item_center[1] >= motion.mouth[1] - 0.18 * size
                ):
                    continue
                mouth_only = True
                index, grasp, held = -1, motion.mouth, box_distance(motion.mouth, item.bbox) / size
            if self.filter_driver and any(
                box_distance(hand, item.bbox) / other_size <= held + 0.07
                and (mouth_only or distance(hand, item_center) / other_size <= distance(grasp, item_center) / size + 0.1)
                for hand, other_size in other_hands
            ):
                continue
            if self.filter_driver and motion.mouth is not None and any(
                box_distance(other_mouth, item.bbox) + 0.03 * size < box_distance(motion.mouth, item.bbox)
                or distance(other_mouth, item_center) + 0.04 * size < distance(motion.mouth, item_center)
                for other_mouth, _ in other_mouths
            ):
                continue
            label = None
            if motion.mouth is not None:
                mouth_distance = box_distance(motion.mouth, item.bbox) / size
                hand_distance = 0.0 if mouth_only else distance(grasp, motion.mouth) / size
                if item.label == "cigarette" and mouth_distance <= 0.28 and hand_distance <= 0.58:
                    label = "smoking"
                elif item.label == "food" and mouth_distance <= 0.35 and hand_distance <= 0.82:
                    label = "eating"
                elif item.label in ("cup", "bottle") and mouth_distance <= 0.33 and hand_distance <= 0.96:
                    prev_dwell = self.mouth_dwell.get(index)
                    if (prev_dwell is not None and motion.now - prev_dwell[1] <= 0.55
                            and distance(prev_dwell[2], item_center) <= 0.45 * size):
                        dwell_start = prev_dwell[0]
                    else:
                        dwell_start = motion.now
                    active_dwell[index] = (dwell_start, motion.now, item_center)
                    latched = self.raised.get(index)
                    continuous = (latched is not None and motion.now - latched[0] <= 0.75
                                  and distance(latched[1], item_center) <= 0.48 * size)
                    raised = (not mouth_only and any(
                        previous.mouth is not None and index in previous.wrists
                        and previous.wrists[index][1] - previous.mouth[1]
                        > wrist[1] - motion.mouth[1] + 0.06 * size
                        for previous in self.history
                    ))
                    sustained = (motion.now - dwell_start >= 0.15) or (raw_pitch is not None and raw_pitch <= -10.0)
                    if not self.drink_require_lift or continuous or raised or sustained:
                        label = "drinking"
                        held_drinks[index] = (motion.now, item_center)
            if label:
                if mouth_only:
                    hand_quality = 0.75
                elif index in refined:
                    hand_quality = 0.88
                else:
                    kpt_conf = float(motion.person.keypoints[index, 2])
                    hand_quality = kpt_conf if kpt_conf >= self.minimum else 0.72
                confidence = min(item.conf, motion.person.conf, hand_quality)
                alignment = self.align_target(gaze, item.label, item.bbox, size)
                context = gaze_context(gaze, on_object=bool(alignment.get("aligned")))
                reasons = (f"gaze_{context}",) if context in ("on_road", "off_road", "on_object") else ()
                score = confidence * (1 - 0.3 * min(held, 0.5))
                if context == "on_object":
                    score = min(1.0, score + 0.05)
                obj_side = _hand_side_from_index(index) or _hand_side_from_point(item_center, motion, self.minimum)
                self.keep(evidence, label, Evidence(score, item.bbox, reasons, obj_side))
                if not mouth_only:
                    self.links.append((grasp, item_center))
        self.mouth_dwell = active_dwell
        self.raised.update(held_drinks)

    def rubbing(self, motion: Motion, eyes: dict[int, np.ndarray], size: float) -> int | None:
        """返回出现往复揉动的 COCO 眼部关键点索引。"""
        for wrist_index, wrist in motion.wrists.items():
            for eye_index, eye in eyes.items():
                if distance(wrist, eye) > 0.24 * size:
                    continue
                path = []
                for previous in reversed(self.history):
                    old_eye = previous.person.point(eye_index, self.minimum)
                    old_wrist = previous.wrists.get(wrist_index)
                    if old_eye is None or old_wrist is None or distance(old_eye, old_wrist) > 0.33 * size:
                        break
                    if path and path[-1][0] - previous.now > 0.45:
                        break
                    path.append((previous.now, (old_wrist - old_eye) / size))
                if len(path) < 5 or path[0][0] - path[-1][0] < 0.45:
                    continue
                points = np.array([point for _, point in path])
                axis = int(np.argmax(np.ptp(points, axis=0)))
                steps = np.diff(points[:, axis])
                directions = np.sign(steps[np.abs(steps) > 0.035])
                if len(directions) >= 3 and np.count_nonzero(np.diff(directions)) >= 2:
                    self.rubbed_hand = _hand_side_from_index(wrist_index)
                    return eye_index
        return None

    def check_interference(self, driver_id: int, people: dict[int, Person],
                           motion: Motion, size: float, *,
                           gaze: Mapping[str, Any] | None = None) -> dict[str, Evidence]:
        assert self.protection is not None
        now = motion.now
        self.passengers = {key: value for key, value in self.passengers.items() if now - value[0] <= 0.7}
        for history in (self.entries, self.face_entries):
            for track_id, entries in list(history.items()):
                while entries and now - entries[0] > 2.1:
                    entries.popleft()
                if not entries:
                    del history[track_id]
        self.contact = {key: value for key, value in self.contact.items() if now - value[1] <= 0.45}
        self.coupled_at = {key: value for key, value in self.coupled_at.items() if now - value <= 0.8}
        self.opponents = {key: value for key, value in self.opponents.items() if now - value[0] <= 0.45}
        self.shoves = {key: value for key, value in self.shoves.items() if now - value <= 0.40}
        for key, history in list(self.reaches.items()):
            while history and now - history[0] > 1.50:
                history.popleft()
            if not history:
                del self.reaches[key]
        previous = self.history[-2] if len(self.history) > 1 else None
        evidence = {}
        for track_id, person in people.items():
            if track_id == driver_id:
                continue
            segments = arms(person, self.minimum, forearms_only=True)
            reasons = set()
            min_arm_gap = min((segment_distance(a, b) / size for a in segments
                               for b in self.protection.arms), default=float("inf"))
            if min_arm_gap <= 0.015:
                reasons.add("limb_intersection")
            for segment in segments:
                if self.protection.intersects(segment):
                    self.intrusions.append(segment)
                    reasons.add("limb_intrusion")
            for elbow_index in (7, 8):
                elbow = person.point(elbow_index, self.minimum)
                if elbow is not None and any(self.protection.zones(elbow)):
                    reasons.add("limb_intrusion")
            wrist_distance, wrist_gap = float("inf"), float("inf")
            face_block, fast, correlated, body_reaction = False, False, False, False
            body = torso(motion.person, self.minimum)
            anchors = [p for p in (motion.head, motion.shoulders, body, *motion.wrists.values())
                       if p is not None]
            for index in (9, 10):
                wrist = person.point(index, self.minimum)
                if wrist is None:
                    continue
                near_head, chest, arm = self.protection.zones(wrist)
                inside = near_head or chest or arm
                face = (near_head and self.protection.head is not None
                        and distance(wrist, self.protection.head[0]) <= 0.75 * self.protection.head[1])
                if inside:
                    reasons.add("limb_intrusion")
                face_block |= face
                wrist_distance = min(wrist_distance, *(distance(wrist, p) / size for p in anchors))
                wrist_gap = min(wrist_gap, min((distance(wrist, p) / size for p in motion.wrists.values()),
                                               default=float("inf")))
                old = self.passengers.get((track_id, index))
                self.passengers[(track_id, index)] = (now, wrist, inside, face)
                if not inside or old is None or not 0 < now - old[0] <= 0.45:
                    continue
                if not old[2]:
                    entries = self.entries.setdefault(track_id, deque())
                    if not entries or now - entries[-1] > 0.18:
                        entries.append(now)
                if face and not old[3]:
                    entries = self.face_entries.setdefault(track_id, deque())
                    if not entries or now - entries[-1] > 0.18:
                        entries.append(now)
                delta = wrist - old[1]
                # A departing wrist should not count as a forceful intrusion.
                outward = distance(wrist, body) > distance(old[1], body) + 0.07 * size
                fast |= not outward and np.linalg.norm(delta) / (size * (now - old[0])) > 1.05
                if previous is not None and 0 < now - previous.now <= 0.45 and not outward:
                    pairs = [(motion.head, previous.head), (motion.shoulders, previous.shoulders)]
                    pairs += [(point, previous.wrists.get(i)) for i, point in motion.wrists.items()]
                    for pair_index, (current, before) in enumerate(pairs):
                        if current is None or before is None or distance(wrist, current) > 0.62 * size:
                            continue
                        shift = current - before
                        norm = np.linalg.norm(shift)
                        aligned = float(delta @ shift) > 0.45 * np.linalg.norm(delta) * norm
                        reaction = bool(aligned and norm / (size * (now - previous.now)) > 0.45)
                        correlated |= reaction
                        body_reaction |= reaction and pair_index < 2
            close = min_arm_gap < 0.11 and wrist_gap < 0.32
            previous_other = self.opponents.get(track_id)
            self.opponents[track_id] = (now, person)
            if (self.interference == "full" and previous is not None and previous_other is not None
                    and previous.now == previous_other[0] and 0 < now - previous.now <= 0.45):
                self.conflict_motion(track_id, person, previous_other[1], motion, previous, size)
            face_span = self.contact_span(track_id, "face", face_block, now)
            arm_span = self.contact_span(track_id, "arms", close, now)
            if close and correlated:
                self.coupled_at[track_id] = now
            strong = False
            if self.interference == "full":
                if body_reaction and fast and wrist_distance < 0.42:
                    reasons.add("sudden_pose_change")
                    strong = True
                coupled = track_id in self.coupled_at
                if (face_block and len(self.face_entries.get(track_id, ())) >= 2
                        or close and coupled and len(self.entries.get(track_id, ())) >= 3):
                    reasons.add("repeated_intrusion")
                    strong = True
                if face_span >= 0.75 or arm_span >= 0.7 and coupled and min_arm_gap <= 0.04:
                    reasons.add("sustained_interaction")
                    strong = True
            elif self.interference == "crossing":
                strong = "limb_intrusion" in reasons or min_arm_gap < 0.15
            else:
                strong = "limb_intrusion" in reasons
            driver_reaches = self.reaches.get((track_id, "driver"), ())
            passenger_reaches = self.reaches.get((track_id, "other"), ())
            fight = (self.interference == "full" and wrist_distance < 0.75
                     and driver_reaches and passenger_reaches and len(driver_reaches) + len(passenger_reaches) >= 3
                     and now - max(driver_reaches[-1], passenger_reaches[-1]) <= 0.55)
            shove = track_id in self.shoves and wrist_distance < 0.86
            diverted = False
            if gaze_is_valid(gaze) and (strong or fight or shove or "limb_intrusion" in reasons):
                protection = protection_for(person, self.minimum, scale(person, self.minimum))
                targets = {}
                if protection.head is not None:
                    point, radius = protection.head
                    x, y = map(float, point)
                    targets["intruder_face"] = (x - radius, y - radius, x + radius, y + radius)
                targets["intruder_torso"] = protection.torso or person.bbox
                alignments = [self.align_target(gaze, label, box, size) for label, box in targets.items()]
                aligned = any(result.get("aligned") for result in alignments)
                zone = gaze_zone(gaze)
                diverted = (aligned or zone == "passenger_side" or
                            zone not in ("road_ahead", "unknown") and gaze.get("gaze_dynamics") == "saccade")
                strong |= diverted and "limb_intrusion" in reasons
            if strong or fight or shove:
                used = [index for index in (7, 8, 9, 10)
                        if person.point(index, self.minimum) is not None]
                quality = np.mean(person.keypoints[used, 2]) if used else self.minimum
                score = min(motion.person.conf, person.conf, float(quality)) * min(1.0, 0.65 + 0.08 * len(reasons))
                if diverted:
                    score = min(1.0, score + 0.12)
                box = union(motion.person.bbox, person.bbox)
                opponent_context = ("gaze_locked_on_opponent",) if diverted else ()
                if strong:
                    intrusion_context = ("gaze_diverted_to_intruder",) if diverted else ()
                    self.keep(evidence, "driver_interference",
                              Evidence(score, box, tuple(sorted(reasons)) + intrusion_context))
                if shove:
                    self.keep(evidence, "possible_shove",
                              Evidence(score, box, ("rapid_reach_and_body_reaction",) + opponent_context))
                if fight:
                    self.keep(evidence, "possible_fight",
                              Evidence(score, box, ("repeated_reciprocal_reaches",) + opponent_context))
        return evidence

    def conflict_motion(self, track_id: int, other: Person, old_other: Person,
                        motion: Motion, previous: Motion, size: float) -> None:
        driver_shift = displacement(previous.person, motion.person, self.minimum)
        other_shift = displacement(old_other, other, self.minimum)
        driver_body = torso(motion.person, self.minimum)
        other_body = torso(other, self.minimum)
        dt = motion.now - previous.now
        for side, actor, before, target, target_shift, actor_shift, target_size in (
            ("driver", motion.person, previous.person, other_body, other_shift, driver_shift,
             scale(other, self.minimum)),
            ("other", other, old_other, driver_body, driver_shift, other_shift, size),
        ):
            for index in (9, 10):
                wrist, old = actor.point(index, self.minimum), before.point(index, self.minimum)
                if wrist is None or old is None:
                    continue
                reach = wrist - old - actor_shift
                target_gap = distance(wrist, target)
                closing = distance(old, target - target_shift) - target_gap
                if (target_gap > 0.70 * target_size or closing < 0.07 * target_size
                        or np.linalg.norm(reach) < 1.05 * target_size * dt):
                    continue
                history = self.reaches.setdefault((track_id, side), deque())
                if not history or motion.now - history[-1] >= 0.24:
                    history.append(motion.now)
                response = target_shift - actor_shift
                if (side == "other" and target_gap <= 0.53 * size
                        and np.linalg.norm(response) >= 0.48 * size * dt
                        and float(reach @ response) > 0.55 * np.linalg.norm(reach) * np.linalg.norm(response)):
                    self.shoves[track_id] = motion.now

    def contact_span(self, track_id: int, zone: str, touching: bool, now: float) -> float:
        key = (track_id, zone)
        if not touching:
            self.contact.pop(key, None)
            return 0.0
        start, _ = self.contact.get(key, (now, now))
        self.contact[key] = (start, now)
        return now - start
