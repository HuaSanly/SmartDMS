from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from utils import resolve_path

from .inference.driver import DriverLock
from .inference.rules import Evidence, Rules
from .inference.types import BEHAVIOR_LABELS, OBJECT_BEHAVIORS, Backend, BehaviorItem

DEFAULT_CONFIRM = dict(zip(BEHAVIOR_LABELS, (0.55, 0.65, 0.35, 0.25, 0.35, 0.2, 0.24)))


@dataclass
class Event:
    start: float
    last_positive: float
    evidence: Evidence
    samples: int = 1
    confirmed: bool = False
    missing_since: float | None = None


class BehaviorTracker:
    """One tracker per video session. All timestamps are seconds."""

    def __init__(self, config: Mapping[str, Any] | None = None, *, backend: Backend | None = None):
        config = dict(config or {})
        self.roi = tuple(map(float, config.get("driver_roi", (0.045, 0.045, 0.955, 0.955))))
        if (len(self.roi) != 4 or not 0 <= self.roi[0] < self.roi[2] <= 1
                or not 0 <= self.roi[1] < self.roi[3] <= 1):
            raise ValueError("driver_roi must be normalized [x1, y1, x2, y2]")
        self.stride = int(config.get("stride", 4))
        self.acquire_hits = int(config.get("acquire_hits", 2))
        self.reidentify_sec = float(config.get("reidentify_sec", 2.0))
        self.cache_sec = float(config.get("cache_sec", 0.45))
        self.end_sec = float(config.get("end_sec", 0.23))
        self.occlusion_sec = float(config.get("occlusion_sec", 0.42))
        self.minimum = float(config.get("keypoint_conf", 0.35))
        self.filter_driver = config.get("filter_driver", True)
        self.interaction = config.get("interaction", "geometry")
        self.interference = config.get("interference", "full")
        self.temporal = config.get("temporal", True)
        self.confirm = {**DEFAULT_CONFIRM, **config.get("confirm_sec", {})}
        if (self.stride < 1 or self.acquire_hits < 1 or not 0 < self.minimum <= 1
                or any(not math.isfinite(value) or value <= 0 for value in
                       (self.reidentify_sec, self.cache_sec, self.end_sec, self.occlusion_sec))
                or set(self.confirm) != set(BEHAVIOR_LABELS)
                or any(not math.isfinite(value) or value < 0 for value in self.confirm.values())
                or self.interaction not in ("geometry", "objects")
                or self.interference not in ("intrusion", "crossing", "full")):
            raise ValueError("Invalid behavior_tracker configuration")
        if backend is None:
            from .inference.onnx_backend import OnnxBackend

            backend = OnnxBackend(
                resolve_path(config.get("detect_path", "weights/behavior_yolo.onnx")),
                None if self.interaction == "objects" else resolve_path(
                    config.get("pose_path", "weights/yolo26n-pose.onnx")
                ),
                float(config.get("object_conf", 0.25)), float(config.get("pose_conf", 0.35)),
                int(config.get("onnx_threads", 4)),
            )
        self.backend: Backend | None = backend
        self.reset()

    def reset(self) -> None:
        self.lock = DriverLock(self.roi, self.minimum, self.acquire_hits, self.reidentify_sec,
                               filter_driver=self.filter_driver)
        self.rules = Rules(self.minimum, self.interference, self.filter_driver)
        self.events: dict[str, Event] = {}
        self.people = {}
        self.objects = []
        self.candidates: dict[str, Evidence] = {}
        self.observed: set[str] = set()
        self._last_timestamp: float | None = None
        self._last_inference: float | None = None
        self._last_frame_id: int | None = None
        self._last_inferred_frame: int | None = None
        self.last_observation = self._status("awaiting_frame", False)

    def _status(self, state: str, cached: bool) -> dict:
        unsupported = set()
        if self.backend is not None and "cigarette" not in self.backend.object_classes:
            unsupported.add("smoking")
        if self.interaction == "objects":
            unsupported.update(("phone_call", "eye_rubbing", "driver_interference"))
        return {
            "state": state, "cached": cached, "driver_id": self.lock.driver_id,
            "driver_visible": self.lock.driver_id in self.people and state not in (
                "stale", "inference_error", "awaiting_frame",
            ),
            "observed_labels": sorted(self.observed),
            "unsupported_labels": sorted(unsupported),
            "reasons": {label: list(event.evidence.reasons) for label, event in self.events.items()
                        if event.confirmed and event.evidence.reasons},
        }

    def _update_events(self, now: float) -> None:
        for label in BEHAVIOR_LABELS:
            signal = self.candidates.get(label)
            event = self.events.get(label)
            if signal is None:
                if event is None:
                    continue
                unknown = label not in self.observed
                if not event.confirmed:
                    if not unknown or now - event.last_positive > self.occlusion_sec:
                        self.events.pop(label)
                    continue
                if event.missing_since is None:
                    event.missing_since = now
                tolerance = self.occlusion_sec if unknown else self.end_sec
                if now - event.missing_since >= tolerance:
                    self.events.pop(label)
                continue
            if event is None:
                event = self.events[label] = Event(now, now, signal)
            else:
                event.samples += 1
                if not event.confirmed and event.missing_since is not None:
                    event.start, event.samples = now, 1
                event.evidence = signal
                event.last_positive = now
            event.missing_since = None
            event.confirmed |= (not self.temporal or (
                event.samples >= 2 and now - event.start >= self.confirm[label]
            ))
        for label, opposite in (("phone_call", "phone_use"), ("phone_use", "phone_call")):
            if label in self.candidates and opposite in self.events:
                self.events.pop(opposite)

    def run(self, frame: np.ndarray, head: Mapping[str, Any] | None = None, *, timestamp: float | None = None,
            frame_id: int | None = None, single_frame: bool = False) -> list[BehaviorItem]:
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
        current_id = frame_id if frame_id is not None else (self._last_frame_id or 0) + 1
        self._last_frame_id, self._last_timestamp = current_id, now
        cached = self._last_inferred_frame is not None and current_id - self._last_inferred_frame < self.stride
        if self._last_inference is not None and now - self._last_inference > self.cache_sec:
            self.events.clear()
            cached = False
        if not cached:
            try:
                if self.interaction == "objects":
                    self.objects, people = self.backend.infer_objects(frame), []
                else:
                    self.objects, people = self.backend.infer(frame)
            except Exception:
                self.people, self.objects = {}, []
                self.observed, self.candidates = set(), {}
                self._last_inferred_frame = None
                self._update_events(now)
                self.last_observation = self._status("inference_error", False)
                raise
            self._last_inference, self._last_inferred_frame = now, current_id
            previous_id = self.lock.driver_id
            self.people = self.lock.update(people, now, frame.shape[:2])
            driver = self.lock.driver_id
            if previous_id is not None and driver != previous_id:
                self.events.clear()
                self.rules = Rules(self.minimum, self.interference, self.filter_driver)
            self.candidates, self.observed = {}, set()
            if self.interaction == "objects":
                self.observed.update(OBJECT_BEHAVIORS[name] for name in self.backend.object_classes)
                for item in self.objects:
                    self.rules.keep(self.candidates, OBJECT_BEHAVIORS[item.label], Evidence(item.conf, item.bbox))
            elif driver in self.people:
                self.candidates, self.observed = self.rules.analyze(
                    driver, self.people, self.objects, self.backend.object_classes, now, head,
                )
            else:
                self.rules.protection = None
                self.rules.links, self.rules.intrusions = [], []
            if not single_frame:
                self._update_events(now)
        state = "observed" if self.observed else "driver_unavailable"
        self.last_observation = self._status(state, cached)
        if single_frame:
            return []
        height, width = frame.shape[:2]
        results: list[BehaviorItem] = []
        for label, event in self.events.items():
            if not event.confirmed:
                continue
            duration_end = event.last_positive if event.missing_since is not None else now
            x1, y1, x2, y2 = event.evidence.bbox
            x1, y1 = max(0, math.floor(x1)), max(0, math.floor(y1))
            x2, y2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
            if x2 > x1 and y2 > y1:
                results.append(BehaviorItem(label=label, conf=round(event.evidence.conf, 4),
                                            bbox=(x1, y1, x2, y2),
                                            duration_sec=round(duration_end - event.start, 3)))
        return results

    def close(self) -> None:
        self.backend = None
        self.reset()
