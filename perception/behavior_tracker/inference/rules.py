from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .driver import displacement
from .geometry import (Segment, box_distance, center, distance, mean_point, point_segment,
                       scale, segment_distance, torso, union)
from .hands import driver_hands, phone_contacts
from .types import Box, Detection, Person


@dataclass(frozen=True)
class Evidence:
    conf: float
    bbox: Box
    reasons: tuple[str, ...] = ()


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
                 *, phone_use_front: bool = False):
        self.minimum = minimum
        self.interference = interference
        self.filter_driver = filter_driver
        self.phone_use_front = phone_use_front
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
        self.protection: Protection | None = None
        self.links: list[tuple[np.ndarray, np.ndarray]] = []
        self.intrusions: list[Segment] = []

    def analyze(
        self, driver_id: int, people: dict[int, Person], objects: list[Detection],
        object_classes: frozenset[str], now: float, head: Mapping | None,
        hands: list[np.ndarray] | None = None, *,
        phone_head_offsets: tuple[float | None, float | None] = (None, None),
    ) -> tuple[dict[str, Evidence], set[str]]:
        driver = people[driver_id]
        size = scale(driver, self.minimum)
        self.links, self.intrusions = [], []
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
        for hand in owned:
            anchors = [(i, wrists.get(i, driver.point(i - 4, self.minimum))) for i in (9, 10) if i not in refined]
            anchors = [(i, point) for i, point in anchors if point is not None]
            if anchors:
                index, _ = min(anchors, key=lambda pair: distance(pair[1], hand[0]))
                wrists.setdefault(index, hand[0])
                refined[index] = tuple(hand[[0, 4, 8, 12, 16, 20]])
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
        if "phone" in object_classes:
            phones = [item for item in objects if item.label == "phone"]
            if owned or (wrists and (len(ears) == 2 or (len(wrists) == 2 and not phones))):
                observed.update(("phone_call", "phone_use"))
            elif self.phone_use_front and face is not None and shoulders is not None:
                observed.add("phone_use")
            self.phone_interactions(evidence, driver_id, people, phones, motion, ears, size, owned,
                                    allow_pose=not hands, head_offsets=phone_head_offsets)
        if wrists:
            if mouth is not None:
                observed.update(label for item in object_classes if item != "phone"
                                for label in class_behaviors[item])
            self.object_interactions(evidence, driver_id, people, objects, motion, size, refined)
            if eyes:
                observed.add("eye_rubbing")
                if self.rubbing(motion, eyes, size):
                    self.keep(evidence, "eye_rubbing", Evidence(min(driver.conf, 0.8), driver.bbox))
        if "phone_call" in evidence:
            evidence.pop("phone_use", None)
        evidence.update(self.check_interference(driver_id, people, motion, size))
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

    def phone_interactions(self, evidence, driver_id, people, phones, motion, ears, size, hands,
                           *, allow_pose: bool, head_offsets: tuple[float | None, float | None]) -> None:
        reference = np.mean(ears, axis=0) if ears else motion.head
        if reference is None:
            return
        face_x = motion.head[0] if motion.head is not None else reference[0]
        other_hands = (list(self.other_hand_points(driver_id, people))
                       if self.filter_driver and (allow_pose or self.phone_use_front) else [])
        for item in phones:
            x1, y1, x2, y2 = item.bbox
            width, height = x2 - x1, y2 - y1
            if max(width, height) > 0.90 * size:
                continue
            phone = center(item.bbox)
            near_ear = any(abs(phone[0] - face_x) >= 0.13 * size
                           and box_distance(ear, item.bbox) <= 0.24 * size
                           and distance(ear, phone) <= 0.58 * size
                           and ear[1] - 0.24 * size <= phone[1] <= ear[1] + 0.32 * size for ear in ears)
            label = "phone_call" if near_ear else "phone_use"
            front, directed = (self.phone_use_position(item, motion, size, head_offsets)
                               if self.phone_use_front else (False, False))
            in_use_position = near_ear or front or directed or (
                not self.phone_use_front and phone[1] >= reference[1] + 0.14 * size
            )
            if in_use_position:
                contacts = []
                for hand in hands:
                    tips = phone_contacts(hand, item.bbox, size)
                    if len(tips) >= 2:
                        contacts.extend(tips)
                if contacts:
                    grip = min(contacts, key=lambda tip: distance(tip, phone))
                    signal = self.phone_evidence(label, item, motion.person.conf, directed, grip_conf=1.0)
                    self.keep(evidence, label, signal)
                    self.links.append((grip, phone))
                    continue
            pose_grip = False
            if in_use_position and allow_pose and not hands:
                for index, wrist in motion.wrists.items():
                    grip = min(self.grasp_points(motion.person, index, wrist, size),
                               key=lambda point: (box_distance(point, item.bbox), distance(point, phone)))
                    error = box_distance(grip, item.bbox) / size
                    if error > (0.045 if near_ear else 0.09) or distance(wrist, phone) > 0.40 * size:
                        continue
                    if any(box_distance(other, item.bbox) / other_size <= error + 0.06
                           and distance(other, phone) / other_size <= distance(grip, phone) / size + 0.09
                           for other, other_size in other_hands):
                        continue
                    signal = self.phone_evidence(label, item, motion.person.conf, directed,
                                                 grip_conf=float(motion.person.keypoints[index, 2]))
                    self.keep(evidence, label, signal)
                    self.links.append((grip, phone))
                    pose_grip = True
            upright = width >= 0.045 * size and height >= 0.10 * size and width <= 1.22 * height
            if upright and not pose_grip and (front or directed):
                if any(box_distance(other, item.bbox) <= 0.10 * other_size
                       and distance(other, phone) <= 0.36 * other_size for other, other_size in other_hands):
                    continue
                if self.filter_driver and any(
                    track_id != driver_id and box_distance(phone, person.bbox) == 0
                    and (other_shoulders := mean_point(person, (5, 6), self.minimum)) is not None
                    and abs(phone[0] - other_shoulders[0]) + 0.10 * size < abs(phone[0] - motion.shoulders[0])
                    for track_id, person in people.items()
                ):
                    continue
                signal = self.phone_evidence("phone_use", item, motion.person.conf, directed, grip_conf=None)
                self.keep(evidence, "phone_use", signal)

    def phone_evidence(self, label: str, item: Detection, person_conf: float, directed: bool,
                       *, grip_conf: float | None) -> Evidence:
        if label == "phone_call" or not self.phone_use_front:
            return Evidence(min(item.conf, person_conf, 1.0 if grip_conf is None else grip_conf), item.bbox)
        grip = 0.0 if grip_conf is None else 0.08 * grip_conf
        score = (0.73 + 0.18 * item.conf if directed else 0.46 + 0.24 * item.conf) + grip
        reason = "head_oriented_toward_phone" if directed else "phone_in_driver_front_zone"
        return Evidence(min(score, person_conf), item.bbox, (reason,))

    @staticmethod
    def phone_use_position(item: Detection, motion: Motion, size: float,
                           head_offsets: tuple[float | None, float | None]) -> tuple[bool, bool]:
        if item.conf < 0.25 or motion.head is None or motion.shoulders is None or motion.mouth is None:
            return False, False
        phone = center(item.bbox)
        if box_distance(phone, motion.person.bbox) > 0.05 * size or phone[1] > motion.shoulders[1] + 0.75 * size:
            return False, False
        front_x = (motion.head[0] + motion.shoulders[0]) / 2
        below_mouth = abs(phone[0] - front_x) <= 0.52 * size and phone[1] >= motion.mouth[1] + 0.13 * size
        offset = (phone[0] - motion.head[0]) / size
        close_to_face = abs(offset) <= 0.22 and phone[1] >= motion.head[1] + 0.08 * size
        pitch, image_yaw = head_offsets
        # Positive raw head yaw points toward the left side of the image.
        directed = (pitch is not None and image_yaw is not None and pitch >= 6 and abs(image_yaw) >= 12
                    and 0.18 <= abs(offset) <= 0.82 and offset * image_yaw < 0
                    and phone[1] >= motion.mouth[1] + 0.05 * size)
        return below_mouth or close_to_face, directed

    def object_interactions(self, evidence, driver_id, people, objects, motion, size, refined) -> None:
        grasps = {index: refined.get(index) or self.grasp_points(motion.person, index, wrist, size)
                        for index, wrist in motion.wrists.items()}
        other_hands = list(self.other_hand_points(driver_id, people)) if self.filter_driver else []
        held_drinks = {}
        for item in objects:
            if item.label == "phone":
                continue
            item_center = center(item.bbox)
            index, grasp = min(((index, point) for index, points in grasps.items() for point in points),
                               key=lambda row: (box_distance(row[1], item.bbox), distance(row[1], item_center)))
            wrist = motion.wrists[index]
            held = box_distance(grasp, item.bbox) / size
            reach = 0.30 if item.label == "cigarette" else 0.24
            if held > reach or distance(wrist, item_center) > (reach + 0.38) * size:
                continue
            if self.filter_driver and any(
                box_distance(hand, item.bbox) / other_size <= held + 0.07
                and distance(hand, item_center) / other_size <= distance(grasp, item_center) / size + 0.1
                for hand, other_size in other_hands
            ):
                continue
            label = None
            if motion.mouth is not None:
                mouth_distance = box_distance(motion.mouth, item.bbox) / size
                hand_distance = distance(grasp, motion.mouth) / size
                if item.label == "cigarette" and mouth_distance <= 0.24 and hand_distance <= 0.52:
                    label = "smoking"
                elif item.label == "food" and mouth_distance <= 0.22 and hand_distance <= 0.56:
                    label = "eating"
                elif item.label in ("cup", "bottle") and mouth_distance <= 0.19 and hand_distance <= 0.7:
                    latched = self.raised.get(index)
                    continuous = (latched is not None and motion.now - latched[0] <= 0.5
                                  and distance(latched[1], item_center) <= 0.4 * size)
                    raised = any(previous.mouth is not None and index in previous.wrists
                                 and previous.wrists[index][1] - previous.mouth[1]
                                 > wrist[1] - motion.mouth[1] + 0.17 * size
                                 for previous in self.history)
                    if continuous or raised:
                        label = "drinking"
                        held_drinks[index] = (motion.now, item_center)
            if label:
                hand_quality = 0.85 if index in refined else float(motion.person.keypoints[index, 2])
                confidence = min(item.conf, motion.person.conf, hand_quality)
                self.keep(evidence, label, Evidence(confidence * (1 - 0.4 * held), item.bbox))
                self.links.append((grasp, item_center))
        self.raised.update(held_drinks)

    def rubbing(self, motion: Motion, eyes: dict[int, np.ndarray], size: float) -> bool:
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
                    return True
        return False

    def check_interference(self, driver_id: int, people: dict[int, Person],
                           motion: Motion, size: float) -> dict[str, Evidence]:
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
            if strong or fight or shove:
                used = [index for index in (7, 8, 9, 10)
                        if person.point(index, self.minimum) is not None]
                quality = np.mean(person.keypoints[used, 2]) if used else self.minimum
                score = min(motion.person.conf, person.conf, float(quality)) * min(1.0, 0.65 + 0.08 * len(reasons))
                result = Evidence(score, union(motion.person.bbox, person.bbox), tuple(sorted(reasons)))
                if strong:
                    self.keep(evidence, "driver_interference", result)
                if shove:
                    self.keep(evidence, "possible_shove", Evidence(score, result.bbox, ("rapid_reach_and_body_reaction",)))
                if fight:
                    self.keep(evidence, "possible_fight", Evidence(score, result.bbox, ("repeated_reciprocal_reaches",)))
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
