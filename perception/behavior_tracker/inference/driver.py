from __future__ import annotations

from dataclasses import dataclass
from math import log

import numpy as np

from .geometry import box_distance, center, distance, iou, mean_point, parse_box, scale, torso
from .types import Box, Person


FACE_POINTS = (0, 1, 2, 3, 4)
DEFAULT_TRACK_ROI = (0.045, 0.045, 0.955, 0.955)
DEFAULT_SEAT_ROI = (0.25, 0.045, 0.75, 0.955)
DEFAULT_CENTER_ROI = (0.0, 0.0, 1.0, 1.0)


def head_matches_person(box: Box, track_id: int, people: dict[int, Person], minimum: float,
                        *, cached: bool = False) -> bool:
    person = people[track_id]
    anchor = mean_point(person, FACE_POINTS, minimum)
    size = scale(person, minimum)
    face = center(box)
    if anchor is None or (cached and distance(anchor, face) > 0.48 * size):
        # A deep nod or an older pose sample can hide the matching face points.
        shoulders = mean_point(person, (5, 6), minimum)
        if shoulders is None:
            return False
        x, y = face
        x1, y1, x2, y2 = person.bbox
        dx, dy = face - shoulders
        if not (x1 - 0.08 * size <= x <= x2 + 0.08 * size and y1 - 0.10 * size <= y <= y2
                and abs(dx) <= 0.48 * size and -1.30 * size <= dy <= 0.22 * size):
            return False
        return not any(
            other_id != track_id
            and (other_shoulders := mean_point(other, (5, 6), minimum)) is not None
            and distance(face, other_shoulders) <= distance(face, shoulders) + 0.12 * size
            for other_id, other in people.items()
        )

    delta = distance(anchor, face)
    if box_distance(anchor, box) > 0.12 * size or delta > 0.48 * size:
        return False
    for other_id, other in people.items():
        if other_id == track_id:
            continue
        other_anchor = mean_point(other, FACE_POINTS, minimum)
        if (other_anchor is not None and box_distance(other_anchor, box) <= 0.12 * size
                and distance(other_anchor, face) <= delta + 0.06 * size):
            return False
    return True


def displacement(previous: Person, current: Person, minimum: float) -> np.ndarray:
    shared = []
    for index in (0, 1, 2, 5, 6):
        before, after = previous.point(index, minimum), current.point(index, minimum)
        if before is not None and after is not None:
            shared.append(after - before)
    if len(shared) >= 2:
        return np.median(shared, axis=0)
    return torso(current, minimum) - torso(previous, minimum)


def face_drift(previous: Person, current: Person, minimum: float, size: float) -> float | None:
    pairs = [(before, after) for index in FACE_POINTS
             if (before := previous.point(index, minimum)) is not None
             and (after := current.point(index, minimum)) is not None]
    if len(pairs) < 3:
        return None
    before, after = np.asarray(pairs).transpose(1, 0, 2)
    size = max(size, 1.5 * float(np.linalg.norm(np.ptp(before, axis=0))))
    offsets = after - before
    shift = np.median(offsets, axis=0)
    drift = float(np.linalg.norm(shift)) / size
    residual = float(np.median(np.linalg.norm(offsets - shift, axis=1))) / size
    return drift if drift <= 0.25 and residual <= 0.12 else None


@dataclass
class Track:
    person: Person
    last_seen: float
    first_seen: float
    velocity: np.ndarray
    hits: int = 1


class DriverLock:
    def __init__(self, roi: Box, minimum: float, acquire_hits: int, reidentify_sec: float,
                 *, filter_driver: bool, selection: str = "track",
                 switch_dwell_sec: float | None = None,
                 fast_recover_sec: float = 0.40):
        self.roi = roi
        self.minimum = minimum
        self.acquire_hits = acquire_hits
        self.reidentify_sec = reidentify_sec
        self.filter_driver = filter_driver
        self.selection = selection
        self.switch_dwell_sec = (
            (0.0 if selection == "center" else (2.0 if selection == "track" and filter_driver else 0.0))
            if switch_dwell_sec is None else float(switch_dwell_sec)
        )
        self.fast_recover_sec = float(fast_recover_sec)
        self.tracks: dict[int, Track] = {}
        self.driver_id: int | None = None
        self.driver_face: tuple[Person, float] | None = None
        self._has_locked = False
        self.next_id = 1
        self.visible_ids: set[int] = set()
        self.search_reason = "no_candidate"
        self.seat_candidate: int | None = None
        self.seat_hits = 0
        self._switch_candidate: int | None = None
        self._switch_since: float | None = None
        self._switch_last_seen: float | None = None
        self._switch_hits = 0
        self._head_locked_id: int | None = None
        self._head_switch_candidate: int | None = None
        self.head_switch_hits = 0
        self.source: str | None = None

    def _primary_anchor(self, person: Person) -> np.ndarray | None:
        head = mean_point(person, FACE_POINTS, self.minimum)
        if head is not None:
            return head
        shoulders = mean_point(person, (5, 6), self.minimum)
        if shoulders is not None:
            return shoulders
        return torso(person, self.minimum)

    def _in_seat_keep_zone(self, person: Person, shape: tuple[int, int], margin: float = 0.10) -> bool:
        if not self.filter_driver:
            return True
        height, width = shape
        if width <= 0 or height <= 0:
            return True
        anchor = self._primary_anchor(person)
        if anchor is None:
            return False
        x1, y1, x2, y2 = self.roi
        kx1, kx2 = max(0.0, x1 - margin) * width, min(1.0, x2 + margin) * width
        ky1, ky2 = max(0.0, y1 - margin) * height, min(1.0, y2 + margin) * height
        return bool(kx1 <= anchor[0] <= kx2 and ky1 <= anchor[1] <= ky2)

    def _clear_switch_candidate(self) -> None:
        self._switch_candidate = None
        self._switch_since = None
        self._switch_last_seen = None
        self._switch_hits = 0

    def _match_head_anchor(self, observed: dict[int, Person], head_face_bbox: Box | None) -> int | None:
        box = parse_box(head_face_bbox) if head_face_bbox is not None and self.filter_driver else None
        if box is None:
            return None
        matches = [track_id for track_id in observed
                   if head_matches_person(box, track_id, observed, self.minimum)]
        return matches[0] if len(matches) == 1 else None

    def _apply_head_anchor(self, anchor_id: int) -> None:
        self.seat_candidate, self.seat_hits = None, 0
        if self.driver_id is None:
            if self.tracks[anchor_id].hits >= self.acquire_hits:
                self.driver_id = anchor_id
            else:
                self.search_reason = "waiting_for_stable_track"
        elif anchor_id != self.driver_id:
            self.head_switch_hits = self.head_switch_hits + 1 if anchor_id == self._head_switch_candidate else 1
            self._head_switch_candidate = anchor_id
            if self.head_switch_hits >= self.acquire_hits:
                self.driver_id = anchor_id
        if anchor_id == self.driver_id:
            self._head_switch_candidate, self.head_switch_hits = None, 0

    def update(self, people: list[Person], now: float, shape: tuple[int, int],
               *, head_face_bbox: Box | None = None) -> dict[int, Person]:
        for track_id, track in list(self.tracks.items()):
            if now - track.last_seen > self.reidentify_sec:
                del self.tracks[track_id]
        possible = []
        anchored_return = None
        driver_face = None
        if self.driver_face is not None and now - self.driver_face[1] <= self.reidentify_sec:
            driver_face = self.driver_face[0]
        for track_id, track in self.tracks.items():
            age = now - track.last_seen
            is_driver = track_id == self.driver_id
            # Once the locked driver has genuinely been lost for > fast_recover_sec, require new arrivals
            # to pass the center anti-interference dwell gate instead of instantly inheriting driver_id.
            if (is_driver and track_id not in self.visible_ids
                    and self.switch_dwell_sec > 0 and age > self.fast_recover_sec):
                continue
            previous = track.person
            predicted_motion = track.velocity * min(age, 0.35)
            size = scale(previous, self.minimum)
            for index, person in enumerate(people):
                shift = displacement(previous, person, self.minimum)
                delta = distance(predicted_motion, shift) / size
                size_change = abs(log(scale(person, self.minimum) / size))
                overlap = iou(previous.bbox, person.bbox)
                face = None
                if is_driver and driver_face is not None and overlap >= 0.15:
                    face = face_drift(driver_face, person, self.minimum, scale(driver_face, self.minimum))
                motion_matches = delta < 0.65 + min(age, 0.4) and size_change < 0.55
                if is_driver and age > 0.45 and (delta > 0.38 or overlap < 0.38):
                    motion_matches = False
                if motion_matches:
                    previous_head = mean_point(previous, (0, 1, 2), self.minimum)
                    current_head = mean_point(person, (0, 1, 2), self.minimum)
                    anatomy = (distance(previous_head, current_head) / size
                               if previous_head is not None and current_head is not None else 0.0)
                    cost = delta + 0.45 * size_change + 0.18 * anatomy
                elif face is not None:
                    cost = face + 0.20
                else:
                    continue
                coast_penalty = 0.45 if track_id not in self.visible_ids else 0
                candidate = (cost + 0.35 * (1 - overlap) + coast_penalty, track_id, index)
                possible.append(candidate)
                if face is not None and track_id not in self.visible_ids and len(people) == 1:
                    anchored_return = candidate

        if anchored_return is not None:
            _, driver_id, _ = anchored_return
            last_seen = self.tracks[driver_id].last_seen
            # Tracks born during the gap may describe the same returning driver. Preserve older contenders.
            if not any(other_id != driver_id and self.tracks[other_id].first_seen <= last_seen
                       for _, other_id, _ in possible):
                possible = [anchored_return]

        observed, assigned = {}, set()
        for cost, track_id, index in sorted(possible):
            if track_id in observed or index in assigned:
                continue
            if track_id == self.driver_id and any(
                (other_id == track_id or other_index == index)
                and (other_id, other_index) != (track_id, index)
                and other_id not in observed and other_index not in assigned
                and abs(other_cost - cost) < 0.13
                for other_cost, other_id, other_index in possible
            ):
                continue
            track = self.tracks[track_id]
            person = people[index]
            if track_id in self.visible_ids:
                dt = max(now - track.last_seen, 0.01)
                velocity = displacement(track.person, person, self.minimum) / dt
                track.velocity = track.velocity * 0.55 + velocity * 0.45
            else:
                track.velocity = np.zeros(2)
            track.person, track.last_seen, track.hits = person, now, track.hits + 1
            observed[track_id] = person
            assigned.add(index)
        for index, person in enumerate(people):
            if index not in assigned:
                observed[self.next_id] = person
                self.tracks[self.next_id] = Track(person, now, now, np.zeros(2))
                self.next_id += 1

        self.visible_ids = set(observed)

        previous_driver = self.driver_id
        anchor_id = self._match_head_anchor(observed, head_face_bbox)
        self._head_switch_candidate, self.head_switch_hits = None, 0

        # If the locked driver walked completely outside the seat keep zone, release active monitoring
        # while keeping _has_locked=True so any replacement still requires full anti-interference dwell.
        if (self.driver_id in observed and self.filter_driver and self.selection == "track"
                and not self._in_seat_keep_zone(observed[self.driver_id], shape)):
            self.driver_id = None

        driver_in_seat = (
            self.driver_id in observed
            and (self.selection != "seat" or self._in_seat_keep_zone(observed[self.driver_id], shape, margin=0.0))
        )

        if self.selection == "center":
            self.select_center(observed, shape)
        elif driver_in_seat and (self.selection != "seat" or self.switch_dwell_sec > 0):
            # Center-dominant handover: keep current driver unless another person stays clearly closer to screen center for switch_dwell_sec.
            all_scores = self.rank(observed, shape)
            driver_score = next((score for score, cid in all_scores if cid == self.driver_id), -1.0)
            if (not all_scores or all_scores[0][1] == self.driver_id
                    or all_scores[0][0] <= driver_score + 0.045):
                self._clear_switch_candidate()
            else:
                best_id = all_scores[0][1]
                if self.switch_dwell_sec <= 0:
                    self.driver_id = best_id
                    self._clear_switch_candidate()
                else:
                    if (best_id != self._switch_candidate
                            or self._switch_since is None
                            or (self._switch_last_seen is not None and now - self._switch_last_seen > 0.45)):
                        self._switch_candidate = best_id
                        self._switch_since = now
                        self._switch_last_seen = now
                        self._switch_hits = 1
                    else:
                        self._switch_last_seen = now
                        self._switch_hits += 1
                    if (now - self._switch_since + 1e-9 >= self.switch_dwell_sec
                            and self._switch_hits >= max(self.acquire_hits, 2)):
                        self.driver_id = best_id
                        self._clear_switch_candidate()
        elif self.selection == "seat" and self.filter_driver and self.switch_dwell_sec <= 0:
            if anchor_id is not None and (self.driver_id not in observed or anchor_id == self.driver_id):
                self._apply_head_anchor(anchor_id)
            elif self._head_locked_id not in self.tracks:
                self.select_seat(observed, shape)
        elif not self._has_locked or not self.filter_driver:
            # Cold-start acquisition: strictly prioritize the person closest to the center of driver_roi.
            scores = self.rank(observed, shape)
            if not scores:
                self.search_reason = "no_candidate"
            elif self.filter_driver and len(scores) > 1 and scores[0][0] - scores[1][0] <= 0.07:
                if anchor_id is not None and any(cid == anchor_id for _, cid in scores[:2]):
                    if self.tracks[anchor_id].hits >= self.acquire_hits:
                        self.driver_id = anchor_id
                    else:
                        self.search_reason = "waiting_for_stable_track"
                else:
                    self.search_reason = "ambiguous_candidates"
            else:
                track_id = scores[0][1]
                if self.tracks[track_id].hits >= self.acquire_hits or not self.filter_driver:
                    self.driver_id = track_id
                else:
                    self.search_reason = "waiting_for_stable_track"
        else:
            # Post-lock anti-interference gate: original driver is lost/absent; a newcomer must stay
            # centered inside driver_roi continuously for switch_dwell_sec (e.g. 1-3s) before locking.
            scores = [(score, cid) for score, cid in self.rank(observed, shape) if cid != self.driver_id]
            if not scores or (len(scores) > 1 and scores[0][0] - scores[1][0] <= 0.07):
                if self._switch_last_seen is not None and now - self._switch_last_seen > 0.45:
                    self._clear_switch_candidate()
                self.search_reason = "ambiguous_candidates" if len(scores) > 1 else "no_candidate"
            else:
                best_id = scores[0][1]
                if self.switch_dwell_sec <= 0:
                    if self.tracks[best_id].hits >= self.acquire_hits:
                        self.driver_id = best_id
                        self._clear_switch_candidate()
                else:
                    if (best_id != self._switch_candidate
                            or self._switch_since is None
                            or (self._switch_last_seen is not None and now - self._switch_last_seen > 0.45)):
                        self._switch_candidate = best_id
                        self._switch_since = now
                        self._switch_last_seen = now
                        self._switch_hits = 1
                    else:
                        self._switch_last_seen = now
                        self._switch_hits += 1
                    if (now - self._switch_since + 1e-9 >= self.switch_dwell_sec
                            and self._switch_hits >= max(self.acquire_hits, 2)):
                        self.driver_id = best_id
                        self._clear_switch_candidate()
                    else:
                        self.search_reason = "anti_interference_hold"

        if self.driver_id is not None:
            self._has_locked = True
        if self.driver_id != previous_driver:
            self.driver_face = None
            self._head_locked_id = None
        if anchor_id is not None and anchor_id == self.driver_id:
            self._head_locked_id = anchor_id
            self.source = "head_anchor"
        else:
            self.source = "pose_fallback" if self.driver_id is not None else None
        driver = observed.get(self.driver_id)
        if driver is not None and sum(driver.point(i, self.minimum) is not None for i in FACE_POINTS) >= 3:
            self.driver_face = (driver, now)
        return observed

    def select_seat(self, observed: dict[int, Person], shape: tuple[int, int]) -> None:
        height, width = shape
        x1, y1, x2, y2 = self.roi
        left, top, right, bottom = x1 * width, y1 * height, x2 * width, y2 * height
        middle = center((left, top, right, bottom))
        candidates = []
        for track_id, person in observed.items():
            anchor = mean_point(person, FACE_POINTS, self.minimum)
            if anchor is None:
                anchor = mean_point(person, (5, 6), self.minimum)
            if anchor is not None and left <= anchor[0] <= right and top <= anchor[1] <= bottom:
                candidates.append((distance(anchor, middle), track_id != self.driver_id, track_id))
        if not any(track_id == self.driver_id for _, _, track_id in candidates):
            self.driver_id = None
        if not candidates or (candidate := min(candidates)[2]) == self.driver_id:
            self.seat_candidate, self.seat_hits = None, 0
            self.search_reason = "no_candidate"
            return

        self.seat_hits = self.seat_hits + 1 if candidate == self.seat_candidate else 1
        self.seat_candidate = candidate
        self.search_reason = "waiting_for_stable_track"
        if self.seat_hits >= self.acquire_hits:
            self.driver_id = candidate

    def select_center(self, observed: dict[int, Person], shape: tuple[int, int]) -> None:
        self.seat_candidate, self.seat_hits = None, 0
        self._clear_switch_candidate()
        if not observed:
            self.search_reason = "no_candidate"
            return
        if len(observed) == 1:
            self.driver_id = next(iter(observed))
            return
        height, width = shape
        x1, y1, x2, y2 = self.roi
        cx0 = ((x1 + x2) * 0.5 * width) if width > 0 else 0.0
        cy0 = ((y1 + y2) * 0.5 * height) if height > 0 else 0.0
        half_w = max(1.0, (x2 - x1) * 0.5 * width)
        half_h = max(1.0, (y2 - y1) * 0.5 * height)
        ranked: list[tuple[float, int]] = []
        score_map: dict[int, float] = {}
        for track_id, person in observed.items():
            anchor = self._primary_anchor(person)
            if anchor is None:
                anchor = center(person.bbox)
            dx_norm = min(1.0, abs(float(anchor[0]) - cx0) / half_w)
            dy_norm = min(1.0, abs(float(anchor[1]) - cy0) / half_h)
            score = 0.82 * (1.0 - dx_norm) + 0.18 * (1.0 - dy_norm)
            ranked.append((score, track_id))
            score_map[track_id] = score
        ranked.sort(reverse=True)
        best_score, best_id = ranked[0]
        if (self.driver_id in score_map and best_id != self.driver_id
                and best_score <= score_map[self.driver_id] + 0.012):
            return
        self.driver_id = best_id

    def rank(self, observed: dict[int, Person], shape: tuple[int, int]) -> list[tuple[float, int]]:
        height, width = shape
        x1, y1, x2, y2 = self.roi
        box = (x1 * width, y1 * height, x2 * width, y2 * height)
        origin = center(box)
        half_w = max(1.0, (x2 - x1) * width * 0.5)
        diagonal = max(1.0, distance(origin, np.array(box[:2])))
        scores = []
        for track_id, person in observed.items():
            head = mean_point(person, FACE_POINTS, self.minimum)
            shoulders = mean_point(person, (5, 6), self.minimum)
            body = torso(person, self.minimum)
            if y2 >= 0.95 and body[1] >= height and head is not None and shoulders is not None:
                # A close crop can project the torso below the frame. Use visible upper-body points.
                body = (head + shoulders) / 2
            anchors = [(head, 0.38), (shoulders, 0.34), (body, 0.28)]
            inside = sum(weight for point, weight in anchors if point is not None
                         and x1 * width <= point[0] <= x2 * width
                         and y1 * height <= point[1] <= y2 * height)
            head_inside_closeup = (
                y2 >= 0.95 and head is not None
                and x1 * width <= head[0] <= x2 * width
                and y1 * height <= head[1] <= y2 * height
            )
            if inside < 0.6 and not head_inside_closeup:
                continue
            primary = head if head is not None else (shoulders if shoulders is not None else body)
            if not (x1 * width <= primary[0] <= x2 * width):
                continue
            dx_norm = min(1.0, abs(float(primary[0] - origin[0])) / half_w)
            centrality = min(1.0, distance(origin, primary) / diagonal)
            center_score = 0.74 * (1.0 - dx_norm) + 0.16 * (1.0 - centrality) + 0.10 * min(
                scale(person, self.minimum) / max(1.0, width * 0.3), 1.0,
            )
            scores.append((min(inside, 1.0) * 0.15 + 0.78 * center_score + 0.07 * person.conf, track_id))
        return sorted(scores, reverse=True)
