from __future__ import annotations

from math import isfinite
from typing import Any

import numpy as np

from .types import Box, Person

Segment = tuple[np.ndarray, np.ndarray]


def parse_box(value: Any) -> Box | None:
    try:
        x1, y1, x2, y2 = map(float, value)
    except (TypeError, ValueError, OverflowError):
        return None
    if x1 < x2 and y1 < y2 and all(map(isfinite, (x1, y1, x2, y2))):
        return x1, y1, x2, y2
    return None


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def center(box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array(((x1 + x2) / 2, (y1 + y2) / 2))


def box_distance(point: np.ndarray, box: Box) -> float:
    return distance(point, np.clip(point, box[:2], box[2:]))


def point_segment(point: np.ndarray, segment: Segment) -> float:
    start, end = segment
    delta = end - start
    length = float(delta @ delta)
    fraction = float(np.clip((point - start) @ delta / length, 0, 1)) if length else 0
    return distance(point, start + fraction * delta)


def segment_distance(first: Segment, second: Segment) -> float:
    a, b = first
    c, d = second
    ab, cd = b - a, d - c
    cross = ab[0] * cd[1] - ab[1] * cd[0]
    if abs(cross) > 1e-8:
        delta = c - a
        along_ab = (delta[0] * cd[1] - delta[1] * cd[0]) / cross
        along_cd = (delta[0] * ab[1] - delta[1] * ab[0]) / cross
        if 0 <= along_ab <= 1 and 0 <= along_cd <= 1:
            return 0.0
    return min(point_segment(a, second), point_segment(b, second),
               point_segment(c, first), point_segment(d, first))


def iou(a: Box, b: Box) -> float:
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / total if total > 0 else 0.0


def mean_point(person: Person, indices: tuple[int, ...], minimum: float) -> np.ndarray | None:
    points = [p for index in indices if (p := person.point(index, minimum)) is not None]
    return np.mean(points, axis=0) if points else None


def torso(person: Person, minimum: float) -> np.ndarray:
    shoulders = mean_point(person, (5, 6), minimum)
    hips = mean_point(person, (11, 12), minimum)
    if shoulders is not None:
        if hips is not None:
            return (shoulders + hips) / 2
        return shoulders + np.array((0, 0.35 * scale(person, minimum)))
    return center(person.bbox)


def scale(person: Person, minimum: float) -> float:
    left, right = person.point(5, minimum), person.point(6, minimum)
    width = person.bbox[2] - person.bbox[0]
    return max(8.0, 0.3 * width, distance(left, right) if left is not None and right is not None
               else 0.55 * width)


def union(a: Box, b: Box) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
