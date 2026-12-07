"""根据 MediaPipe 面部关键点计算标准二维 ROI 像素框（不做图像裁剪）。"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

__all__ = ["BBox", "compute_roi_bboxes", "empty_roi_bboxes"]

BBox = tuple[int, int, int, int]

# MediaPipe 标准眼睑和内外唇轮廓，左右以驾驶员自身为准。
_ROI_CONTOURS = {
    "left_eye": (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
    "right_eye": (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    "mouth": (
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
    ),
}
_ROI_KEYS = (*_ROI_CONTOURS, "upper_body")


def empty_roi_bboxes() -> dict[str, BBox | None]:
    """返回四键齐全的空像素框字典。"""
    return dict.fromkeys(_ROI_KEYS)


def _clip_box(box: BBox, width: int, height: int) -> BBox | None:
    x1, y1, x2, y2 = box
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def _landmark_box(points: NDArray[np.float32], margin: float) -> BBox | None:
    if not np.isfinite(points).all():
        return None
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    pad_x = max(1.0, float(x2 - x1) * margin)
    pad_y = max(1.0, float(y2 - y1) * margin)
    return (
        math.floor(x1 - pad_x),
        math.floor(y1 - pad_y),
        math.ceil(x2 + pad_x),
        math.ceil(y2 + pad_y),
    )


def compute_roi_bboxes(
    width: int, height: int, landmarks_2d: NDArray[np.float32]
) -> tuple[BBox | None, dict[str, BBox | None]]:
    """返回人脸半开像素框与四个标准 ROI 半开像素框（下游按需自行从原图切片）。"""
    boxes = empty_roi_bboxes()
    face_box = _landmark_box(landmarks_2d, margin=0.10)
    face_bbox = _clip_box(face_box, width, height) if face_box is not None else None
    for name, indices in _ROI_CONTOURS.items():
        box = _landmark_box(landmarks_2d[indices, :], margin=0.25)
        if box is not None:
            boxes[name] = _clip_box(box, width, height)

    if face_bbox is not None:
        x1, y1, x2, y2 = face_bbox
        side = math.ceil((x2 - x1) * 0.8)
        bottom = math.ceil((y2 - y1) * 1.8)
        boxes["upper_body"] = _clip_box((x1 - side, y1, x2 + side, y2 + bottom), width, height)

    return face_bbox, boxes
