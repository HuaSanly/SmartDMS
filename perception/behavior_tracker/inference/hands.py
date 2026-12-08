"""Recover hand landmarks when the full-body pose misses a cropped wrist."""

from pathlib import Path

import cv2
import numpy as np

from .geometry import box_distance, distance, scale
from .types import Box, Person


class HandLandmarker:
    def __init__(self, path: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()), num_hands=4,
            min_hand_detection_confidence=0.23, min_hand_presence_confidence=0.30,
        ))

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        height, width = frame.shape[:2]
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.model.detect(image)
        return [np.array([(point.x * width, point.y * height) for point in hand])
                for hand in result.hand_landmarks]

    def recover_by_phone(self, frame: np.ndarray, box: Box, size: float) -> list[np.ndarray]:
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
        hands = [hand + (x, y) for hand in self.detect(crop)]
        return [hand for hand in hands if len(phone_contacts(hand, box, size, height)) >= 2]

    def close(self) -> None:
        self.model.close()


def phone_contacts(hand: np.ndarray, box: Box, size: float, height: int | None = None) -> list[np.ndarray]:
    x1, y1, x2, y2 = box
    pad = min(0.035 * size, 0.052 * min(x2 - x1, y2 - y1))
    tips = hand[[4, 8, 12, 16, 20]]
    return [tip for tip in tips if (height is None or 0 <= tip[1] < height) and box_distance(tip, box) <= pad]


def driver_hands(hands: list[np.ndarray], driver_id: int, people: dict[int, Person],
                 minimum: float) -> list[np.ndarray]:
    driver = people[driver_id]
    size = scale(driver, minimum)
    result = []
    for hand in hands:
        palm = hand[[0, 5, 9, 13, 17]].mean(axis=0)
        if box_distance(palm, driver.bbox) > 0.13 * size:
            continue
        wrist_matches = []
        for track_id, person in people.items():
            for index in (9, 10):
                wrist = person.point(index, minimum)
                if wrist is not None:
                    gap = distance(wrist, hand[0]) / scale(person, minimum)
                    if gap <= 0.25:
                        wrist_matches.append((gap, track_id))
        if wrist_matches:
            wrist_matches.sort()
            if wrist_matches[0][1] != driver_id or any(
                track_id != driver_id and gap <= wrist_matches[0][0] + 0.07
                for gap, track_id in wrist_matches
            ):
                continue
        elif any(track_id != driver_id and box_distance(palm, person.bbox) <= 0.05 * size
                 for track_id, person in people.items()):
            continue
        result.append(hand)
    return result
