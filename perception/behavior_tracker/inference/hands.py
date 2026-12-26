"""Track hands in full frames and recover missed hands in phone crops."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .geometry import box_distance, distance, scale
from .types import Box, Person


class HandLandmarker:
    def __init__(self, path: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self._vision = vision
        self._base_options = BaseOptions(model_asset_buffer=path.read_bytes())
        self._video_model = self._create_model(vision.RunningMode.VIDEO)
        self._image_model = None
        self._last_timestamp_ms: int | None = None
        self._closed = False

    def _create_model(self, mode: Any) -> Any:
        vision = self._vision
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=self._base_options, running_mode=mode, num_hands=4,
            min_hand_detection_confidence=0.18, min_hand_presence_confidence=0.22,
        ))

    def _image(self, frame: np.ndarray) -> Any:
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    @staticmethod
    def _pixel_landmarks(result: Any, shape: tuple[int, int]) -> list[np.ndarray]:
        height, width = shape
        return [np.array([(point.x * width, point.y * height) for point in hand])
                for hand in result.hand_landmarks]

    def detect(self, frame: np.ndarray, timestamp_ms: int | None = None) -> list[np.ndarray]:
        if self._closed:
            raise RuntimeError("MediaPipe Hand Landmarker has been closed")
        if self._video_model is None:
            self._video_model = self._create_model(self._vision.RunningMode.VIDEO)

        image = self._image(frame)
        now = int(time.perf_counter() * 1000) if timestamp_ms is None else timestamp_ms
        if self._last_timestamp_ms is not None and now <= self._last_timestamp_ms:
            now = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now
        result = self._video_model.detect_for_video(image, now)
        return self._pixel_landmarks(result, frame.shape[:2])

    def recover_by_phone(self, frame: np.ndarray, box: Box, size: float) -> list[np.ndarray]:
        if self._closed:
            raise RuntimeError("MediaPipe Hand Landmarker has been closed")
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        if height - y2 <= 0.32 * h:
            # Give the detector context at the edge, then require contact within real pixels.
            crop = cv2.copyMakeBorder(frame, 0, max(1, height // 6), 0, 0, cv2.BORDER_REFLECT_101)
            x, y = 0, 0
        else:
            x, y = max(0, round(x1 - 0.60 * w)), max(0, round(y1 - 0.60 * h))
            right, bottom = min(width, round(x2 + 0.60 * w)), min(height, round(y2 + 0.60 * h))
            crop = frame[y:bottom, x:right]
        if min(crop.shape[:2]) < 24:
            return []
        if self._image_model is None:
            self._image_model = self._create_model(self._vision.RunningMode.IMAGE)
        result = self._image_model.detect(self._image(crop))
        hands = [hand + (x, y) for hand in self._pixel_landmarks(result, crop.shape[:2])]
        return [hand for hand in hands if len(phone_contacts(hand, box, size, height)) >= 2]

    def reset(self) -> None:
        """Advance the monotonic video clock gap without tearing down the native graph."""
        if self._last_timestamp_ms is not None:
            self._last_timestamp_ms += 2000

    def close(self) -> None:
        self._closed = True
        try:
            if self._video_model is not None:
                self._video_model.close()
        finally:
            self._video_model = None
            if self._image_model is not None:
                self._image_model.close()
                self._image_model = None


def phone_contacts(hand: np.ndarray, box: Box, size: float, height: int | None = None) -> list[np.ndarray]:
    x1, y1, x2, y2 = box
    pad = max(3.0, min(0.075 * size, 0.20 * min(x2 - x1, y2 - y1)))
    points = hand[[0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]]
    return [point for point in points if (height is None or 0 <= point[1] < height) and box_distance(point, box) <= pad]


def _upper_anchor(person: Person, minimum: float) -> np.ndarray:
    pts = [p for i in (0, 1, 2, 3, 4, 5, 6) if (p := person.point(i, minimum)) is not None]
    if pts:
        return np.mean(pts, axis=0)
    x1, y1, x2, y2 = person.bbox
    return np.array(((x1 + x2) * 0.5, y1 + (y2 - y1) * 0.35), dtype=float)


def driver_hands(hands: list[np.ndarray], driver_id: int, people: dict[int, Person],
                 minimum: float) -> list[np.ndarray]:
    driver = people[driver_id]
    size = scale(driver, minimum)
    driver_upper = _upper_anchor(driver, minimum)
    result = []
    for hand in hands:
        palm = hand[[0, 5, 9, 13, 17]].mean(axis=0)
        if box_distance(palm, driver.bbox) > 0.24 * size:
            continue
        wrist_matches = []
        for track_id, person in people.items():
            for index in (9, 10):
                wrist = person.point(index, minimum)
                if wrist is not None:
                    gap = distance(wrist, hand[0]) / scale(person, minimum)
                    if gap <= 0.34:
                        wrist_matches.append((gap, track_id))
        if wrist_matches:
            wrist_matches.sort()
            if wrist_matches[0][1] != driver_id or any(
                track_id != driver_id and gap <= wrist_matches[0][0] + 0.07
                for gap, track_id in wrist_matches
            ):
                continue
        elif any(
            track_id != driver_id
            and box_distance(palm, person.bbox) <= 0.08 * scale(person, minimum)
            and distance(palm, _upper_anchor(person, minimum)) + 0.03 * size < distance(palm, driver_upper)
            for track_id, person in people.items()
        ):
            continue
        result.append(hand)
    return result
