from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypedDict

import numpy as np

OBJECT_NAMES = ("phone", "cigarette", "cup", "bottle", "food")
COCO_OBJECTS = {
    "cell phone": "phone", "cup": "cup", "bottle": "bottle",
    **dict.fromkeys(("banana", "apple", "sandwich", "orange", "hot dog", "pizza", "donut"), "food"),
}
OBJECT_BEHAVIORS = {"phone": "phone_use", "cigarette": "smoking", "cup": "drinking",
                    "bottle": "drinking", "food": "eating"}
INTERACTION_LABELS = (
    "phone_call", "phone_use", "smoking", "drinking", "eating",
    "eye_rubbing", "driver_interference", "possible_shove", "possible_fight",
)
HEAD_POSE_LABELS = ("head_down", "head_turn_left", "head_turn_right")
GAZE_LABELS = ("gaze_down", "gaze_off_road")
LOOK_LABELS = ("look_left", "look_right")
ORIENTATION_LABELS = HEAD_POSE_LABELS + LOOK_LABELS + GAZE_LABELS
FACE_ACTION_LABELS = ("eyes_closed", "yawning")
HEAD_LABELS = ORIENTATION_LABELS + FACE_ACTION_LABELS
BEHAVIOR_LABELS = INTERACTION_LABELS + HEAD_LABELS
SKELETON = ((0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
            (6, 8), (8, 10), (5, 11), (6, 12), (11, 12))
Box = tuple[float, float, float, float]


class BehaviorItem(TypedDict):
    label: str
    conf: float
    bbox: tuple[int, int, int, int]
    duration_sec: float


@dataclass(frozen=True)
class Detection:
    label: str
    conf: float
    bbox: Box


@dataclass(frozen=True)
class Person:
    bbox: Box
    conf: float
    keypoints: np.ndarray  # 17 × (x, y, confidence) in original frame coordinates

    def point(self, index: int, minimum: float) -> np.ndarray | None:
        point = self.keypoints[index]
        return point[:2] if point[2] >= minimum and np.isfinite(point).all() else None


class Backend(Protocol):
    object_classes: frozenset[str]

    def infer(self, frame: np.ndarray) -> tuple[list[Detection], list[Person]]:
        ...

    def infer_objects(self, frame: np.ndarray) -> list[Detection]:
        ...


def object_class_map(names: dict[int, str]) -> dict[int, str]:
    if tuple(names.get(index) for index in range(len(names))) == OBJECT_NAMES:
        return dict(names)
    if len(names) == 80 and set(COCO_OBJECTS) <= set(names.values()):
        return {index: COCO_OBJECTS[name] for index, name in names.items() if name in COCO_OBJECTS}
    raise ValueError(f"Expected DMS classes {OBJECT_NAMES} or official COCO detection classes")
