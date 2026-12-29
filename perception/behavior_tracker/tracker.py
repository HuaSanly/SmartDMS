from __future__ import annotations

import math
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from utils import get_logger, resolve_path

from .inference.driver import DEFAULT_CENTER_ROI, DEFAULT_SEAT_ROI, DEFAULT_TRACK_ROI, DriverLock, head_matches_person
from .inference.face_actions import MOUTH, OCCLUSION_REGIONS, FaceActions, opening
from .inference.geometry import box_distance, center, distance, iou, mean_point, scale
from .inference.hands import HandLandmarker, driver_hands, phone_contacts
from .inference.orientation import Orientation, driver_head, head_face_box, number
from .inference.rules import (MIRROR_GLANCE_ZONES, Evidence, GazeCoupling, Rules, gaze_context,
                              gaze_is_valid, gaze_object_alignment, gaze_zone)
from .inference.types import (BEHAVIOR_LABELS, FACE_ACTION_LABELS, GAZE_LABELS, HEAD_LABELS, INTERACTION_LABELS,
                              LOOK_LABELS, OBJECT_BEHAVIORS, ORIENTATION_LABELS, Backend, BehaviorItem, Box,
                              Detection, Person)

logger = get_logger(__name__)
DEFAULT_CONFIRM = {
    "phone_call": 0.55, "phone_use": 0.65, "smoking": 0.35, "drinking": 0.25, "eating": 0.35,
    "eye_rubbing": 0.20, "driver_interference": 0.24, "possible_shove": 0.12, "possible_fight": 0.18,
    "head_down": 0.65, "head_turn_left": 0.75, "head_turn_right": 0.75,
    "look_left": 0.75, "look_right": 0.75, "gaze_down": 0.65, "gaze_off_road": 1.0,
    "eyes_closed": 0.70, "yawning": 0.95,
}


@dataclass
class Event:
    start: float
    last_positive: float
    evidence: Evidence
    samples: int = 1
    confirmed: bool = False
    positive_sec: float = 0.0
    missing_since: float | None = None
    missing_tolerance: float = 0.0
    gaze_positive_sec: float = 0.0


EXCLUSIVE_LABELS = (("phone_call", "phone_use"), ("look_left", "look_right"), ("head_turn_left", "head_turn_right"))


class BehaviorTracker:
    """One tracker per video session. All timestamps are seconds."""

    def __init__(self, config: Mapping[str, Any] | None = None, *, backend: Backend | None = None):
        config = dict(config or {})
        self.driver_selection = config.get("driver_selection", "track")
        default_roi = (
            DEFAULT_CENTER_ROI if self.driver_selection == "center"
            else (DEFAULT_SEAT_ROI if self.driver_selection == "seat" else DEFAULT_TRACK_ROI)
        )
        self.roi = tuple(map(float, config.get("driver_roi", default_roi)))
        if (len(self.roi) != 4 or not 0 <= self.roi[0] < self.roi[2] <= 1
                or not 0 <= self.roi[1] < self.roi[3] <= 1):
            raise ValueError("driver_roi must be normalized [x1, y1, x2, y2]")
        stride = config.get("stride", 4)
        stride = None if stride == "auto" else int(stride)
        self.acquire_hits = int(config.get("acquire_hits", 2))
        self.reidentify_sec = float(config.get("reidentify_sec", 2.0))
        raw_switch_dwell = config.get("switch_dwell_sec")
        self.switch_dwell_sec = None if raw_switch_dwell is None else float(raw_switch_dwell)
        self.fast_recover_sec = float(config.get("fast_recover_sec", 0.40))
        self.cache_sec = float(config.get("cache_sec", 0.45))
        self.end_sec = float(config.get("end_sec", 0.23))
        self.occlusion_sec = float(config.get("occlusion_sec", 0.42))
        self.minimum = float(config.get("keypoint_conf", 0.35))
        self.filter_driver = config.get("filter_driver", True)
        self.interaction = config.get("interaction", "geometry")
        self.interference = config.get("interference", "full")
        self.smoking_crop = config.get("smoking_crop", False)
        self.phone_use_front = config.get("phone_use_front", False)
        self.drink_require_lift = bool(config.get("drink_require_lift", True))
        self.loose_mouth_objects = bool(config.get("loose_mouth_objects", False))
        self.pose_head_down = bool(config.get("pose_head_down", True))
        self.temporal = config.get("temporal", True)
        self.always_detect_hands = config.get("always_detect_hands", False)
        onnx_device = config.get("onnx_device", "cpu")
        self.orientation = Orientation(**config.get("head_orientation", {}))
        self.face_actions = FaceActions(**config.get("face_actions", {}))
        coupling = dict(config.get("gaze_coupling") or {})
        coupling.setdefault("off_road_confirm_sec", config.get("confirm_sec", {}).get(
            "gaze_off_road", DEFAULT_CONFIRM["gaze_off_road"],
        ))
        self.gaze_coupling = GazeCoupling(**coupling)
        phone_detect = None
        if self.interaction == "geometry" and (phone_path := config.get("phone_detect_path")):
            path = resolve_path(phone_path)
            if path.is_file():
                phone_detect = path
            else:
                logger.warning("Phone close-up model unavailable: %s", path)
        closeup_detect = None
        if self.interaction == "geometry" and (closeup_path := config.get("closeup_detect_path")):
            path = resolve_path(closeup_path)
            if path.is_file():
                closeup_detect = path
                self.smoking_crop = True
            else:
                logger.warning("Mouth close-up model unavailable: %s", path)
        self.confirm = {**DEFAULT_CONFIRM, **config.get("confirm_sec", {})}
        if ((stride is not None and stride < 1) or self.acquire_hits < 1 or not 0 < self.minimum <= 1
                or any(not math.isfinite(value) or value <= 0 for value in
                       (self.reidentify_sec, self.cache_sec, self.end_sec, self.occlusion_sec, self.fast_recover_sec))
                or (self.switch_dwell_sec is not None and (not math.isfinite(self.switch_dwell_sec) or self.switch_dwell_sec < 0))
                or set(self.confirm) != set(BEHAVIOR_LABELS)
                or any(not math.isfinite(value) or value < 0 for value in self.confirm.values())
                or onnx_device not in ("auto", "cpu", "cuda")
                or self.interaction not in ("geometry", "objects")
                or self.interference not in ("intrusion", "crossing", "full")):
            raise ValueError("Invalid behavior_tracker configuration")
        if self.driver_selection not in ("track", "seat", "center"):
            raise ValueError("driver_selection must be 'track', 'seat', or 'center'")
        if backend is None:
            from .inference.onnx_backend import OnnxBackend

            backend = OnnxBackend(
                resolve_path(config.get("detect_path", "weights/behavior_yolo.onnx")),
                None if self.interaction == "objects" else resolve_path(
                    config.get("pose_path", "weights/yolo26n-pose.onnx")
                ),
                float(config.get("object_conf", 0.25)), float(config.get("pose_conf", 0.35)),
                int(config.get("onnx_threads", 4)),
                device=onnx_device,
                phone_detect=phone_detect,
                closeup_detect=closeup_detect,
            )
            self.onnx_device = backend.device
        else:
            self.onnx_device = None
        self.stride = stride if stride is not None else (2 if self.onnx_device == "cuda" else 4)
        if self.onnx_device is not None:
            logger.info("行为检测已启用 | ONNX=%s | stride=%d", self.onnx_device.upper(), self.stride)
        self.backend: Backend | None = backend
        self.phone_probe = getattr(backend, "infer_phones", None) if phone_detect is not None else None
        self.closeup_probe = getattr(backend, "infer_closeup", None) if closeup_detect is not None else None
        self.hand_model = None
        if self.interaction == "geometry" and (model := config.get("hand_path")):
            path = resolve_path(model)
            if path.is_file():
                self.hand_model = HandLandmarker(path)
            else:
                logger.warning("Hand landmarks unavailable, using pose wrists: %s", path)
        self._hand_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="behavior-hand")
            if self.hand_model is not None and self.always_detect_hands
            else None
        )
        self.reset()

    def reset(self) -> None:
        if self.hand_model is not None:
            if self._hand_executor is not None:
                self._hand_executor.submit(self.hand_model.reset).result()
            else:
                self.hand_model.reset()
        self.lock = DriverLock(self.roi, self.minimum, self.acquire_hits, self.reidentify_sec,
                               filter_driver=self.filter_driver, selection=self.driver_selection,
                               switch_dwell_sec=self.switch_dwell_sec,
                               fast_recover_sec=self.fast_recover_sec)
        self.rules = Rules(self.minimum, self.interference, self.filter_driver, phone_use_front=self.phone_use_front,
                           gaze_coupling=self.gaze_coupling, drink_require_lift=self.drink_require_lift,
                           loose_mouth_objects=self.loose_mouth_objects)
        self.events: dict[str, Event] = {}
        self.people = {}
        self.objects = []
        self.candidates: dict[str, Evidence] = {}
        self.observed: set[str] = set()
        self.interaction_candidates: dict[str, Evidence] = {}
        self.interaction_observed: set[str] = set()
        self.orientation_sample: dict = {}
        self.face_sample: dict = {}
        self.gaze_alignment: list[dict[str, Any]] = []
        self.gaze_sample: Mapping[str, Any] | None = None
        self.hand_samples: list[np.ndarray] = []
        self.closeup_phones: list[Detection] = []
        self.last_phone_probe: float | None = None
        self._last_timestamp: float | None = None
        self._last_inference: float | None = None
        self._last_frame_id: int | None = None
        self._last_inferred_frame: int | None = None
        self._frame_size = (0, 0)
        self._auto_pitch_samples: list[float] = []
        self._auto_gaze_samples: list[float] = []
        self._auto_profile: dict[str, float] = {}
        self._calibrated_driver_id: int | None = None
        self._head_is_non_driver: bool = False
        self.last_observation = self._status("awaiting_frame", False)

    def _status(self, state: str, cached: bool) -> dict:
        height, width = self._frame_size

        def clip_box(box: Box) -> tuple[int, int, int, int]:
            x1, y1, x2, y2 = box
            return (
                min(width, max(0, math.floor(x1))), min(height, max(0, math.floor(y1))),
                min(width, max(0, math.ceil(x2))), min(height, max(0, math.ceil(y2))),
            )

        unsupported = set()
        if self.backend is not None and "cigarette" not in self.backend.object_classes:
            unsupported.add("smoking")
        if self.interaction == "objects":
            unsupported.update(("phone_call", "eye_rubbing", "driver_interference", *FACE_ACTION_LABELS))
        if self.interaction == "objects" or self.interference != "full":
            unsupported.update(("possible_shove", "possible_fight"))
        if self.interaction == "objects" or not self.orientation.enabled:
            unsupported.update(ORIENTATION_LABELS)
        if not self.gaze_coupling.enabled:
            unsupported.update(GAZE_LABELS)
        if not self.gaze_coupling.compat_legacy_labels:
            unsupported.update(LOOK_LABELS)
        driver_visible = self.lock.driver_id in self.people and state not in (
            "inference_error", "awaiting_frame",
        )
        driver_lock = "locked" if driver_visible else ("searching" if self.lock.driver_id is None else "lost")
        lost_reason = (
            "anti_interference_hold"
            if self.lock.search_reason == "anti_interference_hold" and self.lock._switch_candidate is not None
            else "driver_not_visible"
        )
        lock_reason = {"searching": self.lock.search_reason, "lost": lost_reason}.get(driver_lock)
        hand_bboxes = []
        for hand in self.hand_samples:
            if not np.isfinite(hand).all():
                continue
            x1, y1 = hand.min(axis=0) - 10
            x2, y2 = hand.max(axis=0) + 10
            hand_bboxes.append(clip_box((x1, y1, x2, y2)))
        return {
            "state": state, "cached": cached, "driver_id": self.lock.driver_id,
            "driver_visible": driver_visible, "driver_lock": driver_lock, "driver_lock_reason": lock_reason,
            "driver_lock_source": self.lock.source,
            "observed_labels": sorted(self.observed),
            "unsupported_labels": sorted(unsupported),
            "held_labels": sorted(label for label, event in self.events.items()
                                  if event.confirmed and event.missing_since is not None),
            "orientation": dict(self.orientation_sample),
            "face_actions": dict(self.face_sample),
            "occlusion_hint": dict(self.face_sample.get("occlusion_hint", dict.fromkeys(OCCLUSION_REGIONS, False))),
            "gaze_alignment": [dict(item) for item in self.gaze_alignment],
            "behavior_meta": {
                label: {
                    "gaze_context": gaze_context(
                        self.gaze_sample, on_object=any(reason in event.evidence.reasons
                                                       for reason in ("gaze_on_phone", "gaze_on_object")),
                    ),
                    "gaze_zone": gaze_zone(self.gaze_sample),
                    "attention_quadrant": self.orientation_sample.get("attention_quadrant"),
                    "hand_side": event.evidence.hand_side,
                }
                for label, event in self.events.items() if event.confirmed
            },
            "reasons": {label: list(event.evidence.reasons) for label, event in self.events.items()
                        if event.confirmed and event.evidence.reasons},
            "objects": [{"label": item.label, "conf": float(item.conf), "bbox": clip_box(item.bbox)}
                        for item in self.objects],
            "hand_bboxes": hand_bboxes,
            "driver_bbox": clip_box(self.people[self.lock.driver_id].bbox) if driver_visible else None,
            "head_is_non_driver": self._head_is_non_driver,
        }

    def _effective_profile(self, head_data: Mapping | None, eye_gaze: Mapping[str, Any] | None,
                           profile: Mapping[str, Any] | None) -> Any:
        if not self.orientation.auto_baseline or head_data is None:
            return profile
        explicit = dict(profile) if isinstance(profile, Mapping) else {}
        angles = head_data.get("euler_angles")
        raw_pitch = number(angles.get("pitch")) if isinstance(angles, Mapping) else None
        raw_yaw = number(angles.get("yaw")) if isinstance(angles, Mapping) else None
        busy = bool(self.interaction_candidates.keys() & {
            "phone_use", "phone_call", "drinking", "eating", "smoking", "eye_rubbing",
        })
        eyes_closed = bool(eye_gaze and eye_gaze.get("eyes_closed") is True)
        if (not busy and not eyes_closed and raw_pitch is not None and raw_yaw is not None
                and -18.0 <= raw_pitch <= 3.5 and abs(raw_yaw) <= 16.0):
            clamped_p = max(-12.0, min(3.5, raw_pitch))
            if len(self._auto_pitch_samples) < 25:
                self._auto_pitch_samples.append(clamped_p)
                self._auto_profile["pitch_base"] = float(np.median(self._auto_pitch_samples))
            else:
                prev = self._auto_profile.get("pitch_base", clamped_p)
                self._auto_profile["pitch_base"] = 0.985 * prev + 0.015 * clamped_p
            if gaze_is_valid(eye_gaze):
                gp = number(eye_gaze.get("gaze_pitch_down_deg"))
                if gp is not None and -5.0 <= gp <= 23.0:
                    clamped_g = max(0.0, min(21.0, gp))
                    if len(self._auto_gaze_samples) < 25:
                        self._auto_gaze_samples.append(clamped_g)
                        self._auto_profile["gaze_pitch_base"] = float(np.median(self._auto_gaze_samples))
                    else:
                        prev_g = self._auto_profile.get("gaze_pitch_base", clamped_g)
                        self._auto_profile["gaze_pitch_base"] = 0.985 * prev_g + 0.015 * clamped_g
        if not self._auto_profile:
            return profile
        merged = dict(self._auto_profile)
        for k, v in explicit.items():
            if v is not None:
                merged[k] = v
        return merged

    def _expire_missing(self, now: float) -> None:
        for label, event in list(self.events.items()):
            if event.missing_since is not None and now - event.missing_since >= event.missing_tolerance:
                self.events.pop(label)

    def recover_phones(self, frame: np.ndarray, driver: Person, now: float, previous: Evidence | None) -> None:
        if self.phone_probe is None:
            return
        if previous is not None and any(item.label == "phone" and iou(item.bbox, previous.bbox) >= 0.42
                                        for item in self.objects):
            self.closeup_phones = []
            self.last_phone_probe = None
            return
        if self.last_phone_probe is None or now - self.last_phone_probe >= 0.19:
            self.last_phone_probe = now
            height, width = frame.shape[:2]
            size = scale(driver, self.minimum)
            x1, y1, x2, y2 = driver.bbox
            left, top = max(0, round(x1 - 0.06 * size)), max(0, round(y1 - 0.045 * size))
            right, bottom = min(width, round(x2 + 0.06 * size)), min(height, round(y2 + 0.12 * size))
            self.closeup_phones = []
            if min(right - left, bottom - top) >= 48:
                crop = frame[top:bottom, left:right]
                self.closeup_phones = [
                    Detection(item.label, item.conf, tuple(value + offset for value, offset in zip(item.bbox, (left, top) * 2)))
                    for item in self.phone_probe(crop)
                ]
        self.objects = [*self.objects, *(phone for phone in self.closeup_phones
                                       if not any(item.label == "phone" and iou(phone.bbox, item.bbox) >= 0.50
                                                  for item in self.objects))]

    def recover_phone_grip(self, frame: np.ndarray, driver_id: int, person: Person) -> None:
        size = scale(person, self.minimum)
        candidates = [item for item in self.objects if item.label == "phone"
                      and box_distance(center(item.bbox), person.bbox) <= 0.15 * size]
        if not candidates:
            return
        owned = driver_hands(self.hand_samples, driver_id, self.people, self.minimum)
        if any(len(phone_contacts(hand, item.bbox, size, frame.shape[0])) >= 2
               for item in candidates for hand in owned):
            return
        for target in sorted(candidates, key=lambda item: item.conf, reverse=True)[:2]:
            found = self.hand_model.recover_by_phone(frame, target.bbox, size)
            recovered = driver_hands(found, driver_id, self.people, self.minimum)
            if recovered:
                self.hand_samples = [*recovered, *(hand for hand in self.hand_samples
                                                   if all(distance(hand[0], other[0]) > 0.13 * size
                                                          for other in recovered))]
                break

    def smoking_closeup(self, frame: np.ndarray, person: Person, head: Mapping | None, *,
                        gaze: Mapping[str, Any] | None = None,
                        hands: list[np.ndarray] | None = None) -> list[Detection]:
        size = scale(person, self.minimum)
        mouth_box = ((head or {}).get("roi_bboxes") or {}).get("mouth")
        nose = person.point(0, self.minimum)
        mouth = center(mouth_box) if mouth_box is not None else nose
        if mouth is None or any(item.label in ("cigarette", "food", "cup", "bottle")
                                and box_distance(mouth, item.bbox) <= 0.30 * size
                                for item in self.objects):
            return []
        wrists = [point for index in (9, 10) if (point := person.point(index, self.minimum)) is not None]
        fingers = [point for hand in (self.hand_samples if hands is None else hands)
                   for point in hand[[4, 8, 12, 16, 20]]]
        nearest = min((*wrists, *fingers), key=lambda point: distance(point, mouth), default=None)
        if nearest is None:
            return []
        directed = False
        if gaze_is_valid(gaze):
            pitch = number(gaze.get("gaze_pitch_rel_deg"))
            x, y = nearest
            radius = 0.08 * size
            directed = (gaze_zone(gaze) == "lap_phone_zone"
                        or pitch is not None and pitch >= self.gaze_coupling.gaze_down_deg
                        or y >= mouth[1] and gaze_object_alignment(
                            gaze.get("gaze_origin_2d"), gaze.get("gaze_vector_3d"),
                            (x - radius, y - radius, x + radius, y + radius), size,
                            phone_align_deg=self.gaze_coupling.phone_align_deg,
                        )["aligned"])
        if distance(nearest, mouth) > (0.62 if directed else 0.48) * size:
            return []
        target = (mouth + nearest) / 2 if directed else mouth
        side = max(92.0, 0.95 * size)
        if side >= 0.8 * min(frame.shape[:2]):
            return []
        x1, y1 = (max(0, math.floor(value - side / 2)) for value in target)
        x2 = min(frame.shape[1], math.ceil(target[0] + side / 2))
        y2 = min(frame.shape[0], math.ceil(target[1] + side / 2))
        crop = frame[y1:y2, x1:x2]
        if min(crop.shape[:2]) < 40:
            return []
        probe = self.closeup_probe or self.backend.infer_objects
        allowed = {"cigarette"} & set(self.backend.object_classes)
        return [Detection(item.label, item.conf, tuple(value + offset for value, offset in zip(item.bbox, (x1, y1) * 2)))
                for item in probe(crop) if item.label in allowed and item.conf >= 0.22]

    def hand_raised_to_mouth(self, person: Person, head: Mapping | None) -> bool:
        if (not self.smoking_crop
                or not ({"cigarette", "food"} & set(self.backend.object_classes))
                or not head):
            return False
        mouth_box = (head.get("roi_bboxes") or {}).get("mouth")
        if mouth_box is None:
            return False
        size = scale(person, self.minimum)
        for index in (9, 10):
            wrist = person.point(index, self.minimum)
            elbow = person.point(index - 2, self.minimum)
            if (wrist is not None and elbow is not None and wrist[1] <= elbow[1] - 0.12 * size
                    and box_distance(wrist, mouth_box) <= 0.85 * size):
                return True
        return False

    def _update_events(self, now: float, labels: tuple[str, ...], candidates: dict[str, Evidence],
                       observed: set[str], *, gaze: Mapping[str, Any] | None = None) -> None:
        self._expire_missing(now)
        competing = {label for pair in EXCLUSIVE_LABELS for label, other in (pair, pair[::-1])
                     if other in candidates}
        for label in labels:
            signal = candidates.get(label)
            event = self.events.get(label)
            if signal is None:
                if event is None:
                    continue
                if (label == "phone_call" and "phone_use" in candidates
                        and "gaze_on_phone" in candidates["phone_use"].reasons):
                    self.events.pop(label)
                    continue
                if not event.confirmed and (label in competing or
                                            label in HEAD_LABELS and label in observed):
                    self.events.pop(label)
                    continue
                tolerance = self.end_sec if label in observed else self.occlusion_sec
                if (label == "head_down" and event.confirmed and label not in observed
                        and self.lock.driver_id in self.people):
                    tolerance = max(tolerance, self.orientation.down_missing_sec)
                if (label == "phone_use" and event.confirmed and gaze_is_valid(gaze)
                        and self.lock.driver_id in self.people
                        and not any(item.label == "phone" and iou(event.evidence.bbox, item.bbox) >= 0.25
                                    for item in self.objects)):
                    if gaze_zone(gaze) == "lap_phone_zone" or gaze_object_alignment(
                        gaze.get("gaze_origin_2d"), gaze.get("gaze_vector_3d"), event.evidence.bbox,
                        scale(self.people[self.lock.driver_id], self.minimum),
                        phone_align_deg=self.gaze_coupling.phone_align_deg,
                    )["aligned"]:
                        tolerance = max(self.occlusion_sec, self.gaze_coupling.phone_gaze_occlusion_sec)
                if event.missing_since is None:
                    event.missing_since = now
                    event.missing_tolerance = tolerance
                else:
                    event.missing_tolerance = min(event.missing_tolerance, tolerance)
                event.gaze_positive_sec = 0.0
                continue
            threshold = self.confirm[label]
            if label == "driver_interference" and "gaze_diverted_to_intruder" in signal.reasons:
                threshold = min(threshold, self.gaze_coupling.interference_gaze_confirm_sec)
            if label == "gaze_off_road":
                legal_glance = signal.reasons[0] in MIRROR_GLANCE_ZONES
                if event is not None and legal_glance != (event.evidence.reasons[0] in MIRROR_GLANCE_ZONES):
                    event = None
                threshold = (self.gaze_coupling.mirror_glance_exempt_sec if legal_glance
                             else self.gaze_coupling.off_road_confirm_sec)
            if event is None:
                event = self.events[label] = Event(now, now, signal)
            else:
                if now > event.last_positive:
                    event.samples += 1
                    if event.missing_since is None:
                        event.positive_sec += now - event.last_positive
                        if ("gaze_on_phone" in signal.reasons and "gaze_on_phone" in event.evidence.reasons):
                            event.gaze_positive_sec += now - event.last_positive
                event.evidence = signal
                event.last_positive = now
            event.missing_since = None
            if "gaze_on_phone" not in signal.reasons:
                event.gaze_positive_sec = 0.0
            accelerated = ("gaze_on_phone" in signal.reasons
                           and event.gaze_positive_sec + 1e-9 >= self.gaze_coupling.phone_gaze_confirm_sec)
            event.confirmed |= (not self.temporal or (
                event.samples >= 2 and (event.positive_sec + 1e-9 >= threshold or accelerated)
            ))
        self._expire_missing(now)
        for first, second in EXCLUSIVE_LABELS:
            for label, opposite in ((first, second), (second, first)):
                if label in candidates and label in self.events and self.events[label].confirmed:
                    self.events.pop(opposite, None)

    def run(self, frame: np.ndarray, head: Mapping[str, Any] | None = None, *, timestamp: float | None = None,
            frame_id: int | None = None, single_frame: bool = False,
            eye_gaze: Mapping[str, Any] | None = None,
            profile: Mapping[str, Any] | None = None) -> list[BehaviorItem]:
        if self.backend is None:
            raise RuntimeError("BehaviorTracker has been closed")
        if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size or frame.dtype != np.uint8:
            raise ValueError("frame must be a nonempty H×W×3 uint8 BGR array")
        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        if (self._last_timestamp is not None and now < self._last_timestamp
                or frame_id is not None and self._last_frame_id is not None
                and frame_id < self._last_frame_id):
            self.reset()
        if single_frame:
            self.reset()
            self.lock.acquire_hits = 1
        self._frame_size = frame.shape[:2]
        if self._last_timestamp is not None and now - self._last_timestamp > self.cache_sec:
            for label in HEAD_LABELS:
                event = self.events.get(label)
                if (label == "head_down" and event is not None and event.confirmed
                        and now - event.last_positive < self.orientation.down_missing_sec):
                    if event.missing_since is None:
                        event.missing_since = self._last_timestamp
                        event.missing_tolerance = self.orientation.down_missing_sec
                else:
                    self.events.pop(label, None)
        current_id = frame_id if frame_id is not None else (self._last_frame_id or 0) + 1
        self._last_frame_id, self._last_timestamp = current_id, now
        cached = self._last_inferred_frame is not None and current_id - self._last_inferred_frame < self.stride
        if self._last_inference is not None and now - self._last_inference > self.cache_sec:
            for label in INTERACTION_LABELS:
                self.events.pop(label, None)
            cached = False
        hand_future: Future[list[np.ndarray]] | None = None
        if not cached:
            if self.hand_model is not None and self.always_detect_hands and self._hand_executor is not None:
                hand_future = self._hand_executor.submit(
                    self.hand_model.detect, frame, timestamp_ms=int(now * 1000)
                )
            try:
                if self.interaction == "objects":
                    self.objects, people = self.backend.infer_objects(frame), []
                else:
                    self.objects, people = self.backend.infer(frame)
            except Exception:
                if hand_future is not None:
                    try:
                        hand_future.result()
                    except Exception:
                        pass
                self.people, self.objects = {}, []
                self.observed, self.candidates = set(), {}
                self.interaction_observed, self.interaction_candidates = set(), {}
                self.orientation_sample = {}
                self.face_sample, self.hand_samples = {}, []
                self.gaze_alignment, self.gaze_sample = [], None
                self._last_inferred_frame = None
                self._update_events(now, BEHAVIOR_LABELS, {}, set())
                self.last_observation = self._status("inference_error", False)
                raise
            self._last_inference, self._last_inferred_frame = now, current_id
            previous_id = self.lock.driver_id
            self.people = self.lock.update(people, now, frame.shape[:2], head_face_bbox=head_face_box(head))
            driver = self.lock.driver_id
            if previous_id is not None and driver != previous_id:
                self.events.clear()
                self.rules = Rules(self.minimum, self.interference, self.filter_driver,
                                   phone_use_front=self.phone_use_front, gaze_coupling=self.gaze_coupling,
                                   drink_require_lift=self.drink_require_lift,
                                   loose_mouth_objects=self.loose_mouth_objects)
                self.closeup_phones, self.last_phone_probe = [], None
                self.interaction_candidates = {}
            if driver is not None:
                if self._calibrated_driver_id is not None and driver != self._calibrated_driver_id:
                    self._auto_pitch_samples.clear()
                    self._auto_gaze_samples.clear()
                    self._auto_profile.clear()
                self._calibrated_driver_id = driver
        driver = self.lock.driver_id
        matched_head = driver_head(head, driver, self.people, self.minimum, cached=cached) if driver in self.people else None
        hbox = head_face_box(head)
        self._head_is_non_driver = bool(
            driver in self.people and matched_head is None and hbox is not None
            and any(oid != driver and head_matches_person(hbox, oid, self.people, self.minimum, cached=cached)
                    for oid in self.people)
        )
        head_data = matched_head[0] if matched_head else None
        gaze = eye_gaze if matched_head and self.gaze_coupling.enabled else None
        hint = None
        self.gaze_alignment = []
        if not cached:
            previous_phone = self.interaction_candidates.get("phone_call") or self.interaction_candidates.get("phone_use")
            self.interaction_candidates, self.interaction_observed = {}, set()
            self.hand_samples = []
            if hand_future is not None:
                self.hand_samples = hand_future.result()
            elif self.hand_model is not None and self.always_detect_hands:
                self.hand_samples = self.hand_model.detect(frame, timestamp_ms=int(now * 1000))
            if self.interaction == "objects":
                self.interaction_observed.update(OBJECT_BEHAVIORS[name] for name in self.backend.object_classes)
                for item in self.objects:
                    self.rules.keep(self.interaction_candidates, OBJECT_BEHAVIORS[item.label],
                                    Evidence(item.conf, item.bbox))
            elif driver in self.people:
                mouth = number(eye_gaze.get("mar")) if eye_gaze is not None else (
                    opening(head_data, MOUTH) if head_data else None
                )
                person = self.people[driver]
                self.recover_phones(frame, person, now, previous_phone)
                wrists_missing = any(person.point(i, self.minimum) is None for i in (9, 10))
                wrists = [point for i in (9, 10) if (point := person.point(i, self.minimum)) is not None]
                rois = (head_data or {}).get("roi_bboxes") or {}
                hand_near_eye = any(
                    box_distance(wrist, rois[side]) <= 0.22 * scale(person, self.minimum)
                    for wrist in wrists for side in ("left_eye", "right_eye") if rois.get(side) is not None
                )
                if self.hand_model is not None and (
                    self.always_detect_hands
                    or any(item.label in ("phone", "cigarette", "cup", "bottle", "food")
                           for item in self.objects) or (mouth is not None and mouth >= 0.36)
                    or hand_near_eye or self.hand_raised_to_mouth(person, head_data)
                ):
                    if not self.always_detect_hands:
                        self.hand_samples = self.hand_model.detect(frame, timestamp_ms=int(now * 1000))
                    if self.phone_probe is not None:
                        self.recover_phone_grip(frame, driver, person)
                owned = driver_hands(self.hand_samples, driver, self.people, self.minimum)
                if head_data is not None:
                    hint = self.face_actions.occlusion(head_data, owned, wrists, self.objects)
                if self.smoking_crop and ("cigarette" in self.backend.object_classes):
                    crop_gaze = None if hint and (hint["left_eye"] or hint["right_eye"]) else gaze
                    closeups = self.smoking_closeup(frame, person, head_data, gaze=crop_gaze, hands=owned)
                    if closeups:
                        self.objects = [*self.objects, *closeups]
                        if head_data is not None:
                            hint = self.face_actions.occlusion(head_data, owned, wrists, self.objects)
                active_mouth_ev = [
                    ev.evidence.bbox for lbl in ("smoking", "drinking", "eating")
                    if (ev := self.events.get(lbl)) is not None and ev.confirmed and now - ev.last_positive <= 0.90
                ]
                if active_mouth_ev:
                    psize = scale(person, self.minimum)
                    self.objects = [
                        item for item in self.objects
                        if not (
                            item.label == "phone" and item.conf < 0.48
                            and any(box_distance(center(item.bbox), mb) <= 0.28 * psize for mb in active_mouth_ev)
                        )
                    ]
                phone_offsets = (None, None)
                if self.phone_use_front and head_data is not None:
                    pitch, yaw = self.orientation.head_offsets(head_data, profile)
                    phone_offsets = (pitch, None if yaw is None else yaw * self.orientation.yaw_sign)
                self.interaction_candidates, self.interaction_observed = self.rules.analyze(
                    driver, self.people, self.objects, self.backend.object_classes, now,
                    head_data, self.hand_samples, phone_head_offsets=phone_offsets,
                    eye_gaze=eye_gaze if matched_head else None, occlusion_hint=hint,
                )
            else:
                self.rules.protection = None
                self.rules.links, self.rules.intrusions = [], []
        orientation_candidates, orientation_observed = {}, set()
        self.orientation_sample = {}
        self.face_sample = {}
        if matched_head:
            head_data, box = matched_head
            confirmed = {label for label, event in self.events.items() if event.confirmed}
            person = self.people[driver]
            confidence = person.conf
            if hint is None:
                owned = driver_hands(self.hand_samples, driver, self.people, self.minimum)
                wrists = [point for i in (9, 10) if (point := person.point(i, self.minimum)) is not None]
                hint = self.face_actions.occlusion(head_data, owned, wrists, self.objects)
            candidates, observed, self.face_sample = self.face_actions.analyze(
                head_data, box, (), confirmed, confidence, profile, eye_gaze=eye_gaze,
                interactions=self.interaction_candidates, rubbed_eye=self.rules.rubbed_eye, occlusion_hint=hint,
            )
            face_hint = self.face_sample["occlusion_hint"]
            orientation_eye = eye_gaze
            if eye_gaze is not None and self.face_sample["eyes_blocked"]:
                orientation_eye = {**eye_gaze, "eyes_closed": None}
                if face_hint["left_eye"] or face_hint["right_eye"]:
                    orientation_eye["gaze_valid"] = False
            gaze = orientation_eye if self.gaze_coupling.enabled else None
            if self.orientation.enabled:
                eff_profile = self._effective_profile(head_data, orientation_eye, profile)
                phone_active = ("phone_use" in self.interaction_candidates) or ("phone_use" in confirmed)
                orientation_candidates, orientation_observed, self.orientation_sample = self.orientation.analyze(
                    head_data, box, orientation_eye, eff_profile, confirmed, confidence, self.gaze_coupling,
                    phone_active=phone_active,
                )
                if gaze_zone(gaze) == "road_ahead":
                    self.events.pop("gaze_off_road", None)
                    if self.gaze_coupling.vor_suppress_enabled:
                        for label in LOOK_LABELS:
                            self.events.pop(label, None)
                        if "head_down" in orientation_observed and "head_down" not in orientation_candidates:
                            self.events.pop("head_down", None)
            orientation_candidates.update(candidates)
            orientation_observed.update(observed)
            if self.face_sample["eyes_blocked"]:
                self.events.pop("eyes_closed", None)
            if self.face_sample["mouth_covered"]:
                self.events.pop("yawning", None)
            if gaze_is_valid(gaze):
                self.gaze_alignment = self.rules.gaze_alignment
                if cached:
                    self.gaze_alignment = [
                        {"label": item["label"], "bbox": item["bbox"], **gaze_object_alignment(
                            gaze.get("gaze_origin_2d"), gaze.get("gaze_vector_3d"), item["bbox"],
                            scale(person, self.minimum), phone_align_deg=self.gaze_coupling.phone_align_deg,
                        )}
                        for item in self.gaze_alignment
                    ]
        elif self.pose_head_down and self.orientation.enabled and driver in self.people:
            person = self.people[driver]
            left_s, right_s = person.point(5, self.minimum), person.point(6, self.minimum)
            nose = person.point(0, min(self.minimum, 0.20))
            if left_s is not None and right_s is not None and nose is not None and distance(left_s, right_s) >= 24.0:
                size = scale(person, self.minimum)
                shoulders_mid = (left_s + right_s) / 2
                ears_mid = mean_point(person, (3, 4), min(self.minimum, 0.20))
                vertical_gap = (shoulders_mid[1] - nose[1]) / size
                ear_drop = (nose[1] - ears_mid[1]) / size if ears_mid is not None else 0.0
                if (abs(nose[0] - shoulders_mid[0]) <= 0.35 * size
                        and -0.05 <= vertical_gap <= 0.38
                        and (vertical_gap <= 0.27 or ear_drop >= 0.09)):
                    pad_x, pad_y = 0.28 * size, 0.32 * size
                    head_box = (nose[0] - pad_x, nose[1] - pad_y, nose[0] + pad_x, nose[1] + pad_y)
                    orientation_observed.add("head_down")
                    orientation_candidates["head_down"] = Evidence(person.conf, head_box, ("pose_head_drop",))
                    self.orientation_sample = {"attention_source": "pose_fallback"}
        self.gaze_sample = gaze
        if not single_frame:
            if not cached:
                self._update_events(now, INTERACTION_LABELS, self.interaction_candidates,
                                    self.interaction_observed, gaze=gaze)
            self._update_events(now, HEAD_LABELS, orientation_candidates, orientation_observed)
        self.candidates = self.interaction_candidates | orientation_candidates
        self.observed = self.interaction_observed | orientation_observed
        state = "observed" if self.observed else "driver_unavailable"
        self.last_observation = self._status(state, cached)
        if single_frame:
            return []
        height, width = frame.shape[:2]
        results: list[BehaviorItem] = []
        for label, event in self.events.items():
            if not event.confirmed:
                continue
            x1, y1, x2, y2 = event.evidence.bbox
            x1, y1 = max(0, math.floor(x1)), max(0, math.floor(y1))
            x2, y2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
            if x2 > x1 and y2 > y1:
                item = BehaviorItem(label=label, conf=round(event.evidence.conf, 4),
                                    bbox=(x1, y1, x2, y2),
                                    duration_sec=round(event.last_positive - event.start, 3))
                if event.evidence.hand_side in ("left", "right"):
                    item["hand_side"] = event.evidence.hand_side
                results.append(item)
        return results

    def close(self) -> None:
        executor = self._hand_executor
        self._hand_executor = None
        try:
            if self.hand_model is not None:
                if executor is not None:
                    executor.submit(self.hand_model.close).result()
                else:
                    self.hand_model.close()
                self.hand_model = None
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
        self.phone_probe = None
        self.closeup_probe = None
        self.backend = None
        self.reset()
