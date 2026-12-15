"""基于上游二维关键点计算眼嘴开合及闭眼时间统计。"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from math import isfinite
from numbers import Real
from typing import Any

import numpy as np

# MediaPipe 索引，左右以驾驶员自身为准。每组先列水平点对，再列垂直点对。
_LEFT_EYE = (362, 263, 385, 380, 387, 373)
_RIGHT_EYE = (33, 133, 160, 144, 158, 153)
_INNER_LIPS = (78, 308, 82, 87, 13, 14, 312, 317)


def _aspect_ratio(landmarks: np.ndarray, indices: tuple[int, ...]) -> float | None:
    if len(landmarks) <= max(indices):
        return None
    points = landmarks[list(indices)]
    if not np.isfinite(points).all():
        return None
    distances = np.linalg.norm(points[::2] - points[1::2], axis=1)
    width = distances[0]
    if width <= 1e-6 or not np.isfinite(distances).all():
        return None
    return float(distances[1:].mean() / width)


def _profile_value(profile: Any, name: str) -> Any:
    return profile.get(name) if isinstance(profile, Mapping) else getattr(profile, name, None)


class EyeState:
    """使用采集时间而非帧数统计双眼闭合和完整眨眼。"""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.closed_threshold = float(config.get("ear_closed_threshold", 0.20))
        self.baseline_ratio = float(config.get("ear_baseline_ratio", 0.65))
        self.reopen_margin = float(config.get("ear_reopen_margin", 0.02))
        self.window_sec = float(config.get("window_sec", 60.0))
        self.min_observation_sec = float(config.get("min_observation_sec", 5.0))
        self.max_gap_sec = float(config.get("max_gap_sec", 0.35))
        self.blink_min_sec = float(config.get("blink_min_sec", 0.06))
        self.blink_max_sec = float(config.get("blink_max_sec", 0.45))
        values = (
            self.closed_threshold, self.baseline_ratio, self.reopen_margin, self.window_sec,
            self.min_observation_sec, self.max_gap_sec, self.blink_min_sec, self.blink_max_sec,
        )
        if not all(isfinite(value) for value in values) or not (
            self.closed_threshold > 0
            and 0 < self.baseline_ratio < 1
            and self.reopen_margin >= 0
            and 0 < self.min_observation_sec <= self.window_sec
            and 0 < self.max_gap_sec <= self.window_sec
            and 0 < self.blink_min_sec <= self.blink_max_sec <= self.window_sec
        ):
            raise ValueError("eye_tracker.eye_state 中的开合阈值或时间参数无效")

        self._segments: deque[tuple[float, float, bool]] = deque()
        self._blinks: deque[float] = deque()
        self.reset()

    def reset(self) -> None:
        self._segments.clear()
        self._blinks.clear()
        self._previous: tuple[float, bool | None] | None = None
        self._sample_start: float | None = None
        self._closure_start: float | None = None
        self._left_closed: bool | None = None
        self._right_closed: bool | None = None
        self._context: tuple[Any, float] | None = None

    def measure(
        self, landmarks: Any, profile: Any, timestamp: float | None,
        occlusion_hint: Mapping[str, Any] | None = None,
    ) -> dict[str, float | bool | int | None]:
        """遮挡侧保持未知，打断跨越该帧的闭眼时长和眨眼统计。"""
        baseline = _profile_value(profile, "ear_base")
        threshold = self.closed_threshold
        if isinstance(baseline, Real) and not isinstance(baseline, bool) and isfinite(baseline) and baseline > 0:
            threshold = float(baseline) * self.baseline_ratio

        context = (_profile_value(profile, "user_id"), threshold)
        has_time = timestamp is not None and isfinite(timestamp)
        if not has_time or context != self._context or (
            self._previous is not None and timestamp < self._previous[0]
        ):
            self.reset()
            self._context = context

        if self._previous is not None and timestamp - self._previous[0] > self.max_gap_sec:
            self._previous = None
            self._closure_start = None
            self._left_closed = self._right_closed = None

        points = np.asarray(landmarks, dtype=np.float64) if landmarks is not None else None
        left = right = mar = None
        if points is not None and points.ndim == 2 and points.shape[1] == 2:
            left = _aspect_ratio(points, _LEFT_EYE)
            right = _aspect_ratio(points, _RIGHT_EYE)
            mar = _aspect_ratio(points, _INNER_LIPS)

        hint = occlusion_hint or {}
        left_covered, right_covered = bool(hint.get("left_eye")), bool(hint.get("right_eye"))
        self._left_closed = self._is_closed(None if left_covered else left, self._left_closed, threshold)
        self._right_closed = self._is_closed(None if right_covered else right, self._right_closed, threshold)
        both_valid = self._left_closed is not None and self._right_closed is not None
        closed = (self._left_closed and self._right_closed) if both_valid else None

        blink_count = blink_rate = perclos = None
        if has_time:
            self._observe(timestamp, closed)
            blink_count, blink_rate, perclos = self._summarize(timestamp)

        return {
            "ear_left": left,
            "ear_right": right,
            "ear_avg": (left + right) / 2 if both_valid else None,
            "mar": None if hint.get("mouth") else mar,
            "left_eye_closed": self._left_closed,
            "right_eye_closed": self._right_closed,
            "eyes_closed": closed,
            "eye_occluded": left_covered or right_covered,
            "blink_count": blink_count,
            "blink_rate": blink_rate,
            "perclos": perclos,
        }

    def _is_closed(self, ear: float | None, was_closed: bool | None, threshold: float) -> bool | None:
        if ear is None:
            return None
        return ear <= threshold + (self.reopen_margin if was_closed else 0.0)

    def _append_segment(self, start: float, end: float, closed: bool) -> None:
        if self._segments and self._segments[-1][1:] == (start, closed):
            start = self._segments.pop()[0]
        self._segments.append((start, end, closed))

    def _observe(self, timestamp: float, closed: bool | None) -> None:
        previous = self._previous
        if previous is not None and timestamp == previous[0] and closed is not None:
            return
        if previous is None or timestamp != previous[0]:
            self._sample_start = previous[0] if previous is not None else None
        self._previous = (timestamp, closed)
        if previous is None or previous[1] is None or closed is None:
            self._closure_start = None
            return

        start, was_closed = previous
        if was_closed == closed:
            self._append_segment(start, timestamp, closed)
            return

        # 将睁闭转换估计在相邻观测的中点，按秒累计各状态占用时长。
        transition = start + (timestamp - start) / 2
        self._append_segment(start, transition, was_closed)
        self._append_segment(transition, timestamp, closed)
        if closed:
            self._closure_start = transition
        elif self._closure_start is not None:
            duration = transition - self._closure_start
            if self.blink_min_sec <= duration <= self.blink_max_sec:
                self._blinks.append(transition)
            self._closure_start = None

    def discard_current(self, timestamp: float, *, left: bool, right: bool) -> tuple[int | None, float | None, float | None]:
        """撤销本帧的闭眼统计，保留之前的有效观测。"""
        if self._previous is not None and self._previous[0] == timestamp:
            start = self._sample_start
            if start is not None:
                while self._segments and self._segments[-1][1] > start:
                    begin, _, closed = self._segments.pop()
                    if begin < start:
                        self._segments.append((begin, start, closed))
                while self._blinks and self._blinks[-1] > start:
                    self._blinks.pop()
            self._previous = (timestamp, None)
            self._closure_start = None
            if left:
                self._left_closed = None
            if right:
                self._right_closed = None
        return self._summarize(timestamp)

    def _summarize(self, timestamp: float) -> tuple[int | None, float | None, float | None]:
        cutoff = timestamp - self.window_sec
        while self._segments and self._segments[0][1] <= cutoff:
            self._segments.popleft()
        while self._blinks and self._blinks[0] <= cutoff:
            self._blinks.popleft()

        observed = closed_time = 0.0
        for start, end, closed in self._segments:
            duration = end - max(start, cutoff)
            observed += duration
            if closed:
                closed_time += duration
        if observed <= 0:
            return None, None, None

        count = len(self._blinks)
        rate = count * 60.0 / observed if observed >= self.min_observation_sec else None
        return count, rate, closed_time / observed
