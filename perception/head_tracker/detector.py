"""将 MediaPipe 人脸检测结果转换为管线使用的数组。"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from utils import resolve_path

from .roi import BBox, _clip_box, _landmark_box

__all__ = ["FaceLandmarkerDetector", "FaceLandmarkerRawResult"]


@dataclass(frozen=True)
class FaceLandmarkerRawResult:
    """单张人脸的原图像素点、归一化坐标与 MediaPipe 变换矩阵。"""

    detected: bool
    landmarks_2d: NDArray[np.float32] | None = None
    landmarks_norm: NDArray[np.float32] | None = None
    mp_transform_matrix: NDArray[np.float64] | None = None
    other_face_bboxes: tuple[BBox, ...] = ()


class FaceLandmarkerDetector:
    """同步检测多张人脸，并在主驾监测区内维持单一人脸锚点。"""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        cfg = config if config is not None else {}
        running_mode = cfg.get("running_mode", "video")
        if running_mode not in ("video", "image"):
            raise ValueError(f"head_tracker.running_mode 必须是 video 或 image，收到：{running_mode!r}")
        num_faces = int(cfg.get("num_faces", 3))
        if num_faces < 1:
            raise ValueError("head_tracker.num_faces 必须大于或等于 1")
        try:
            x1, y1, x2, y2 = map(float, cfg.get("driver_roi", (0.045, 0.045, 0.955, 0.955)))
        except (TypeError, ValueError) as error:
            raise ValueError("head_tracker.driver_roi 必须是归一化 [x1, y1, x2, y2]") from error
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("head_tracker.driver_roi 必须是归一化 [x1, y1, x2, y2]")
        self.driver_roi = (x1, y1, x2, y2)
        self.driver_lock_timeout_sec = float(cfg.get("driver_lock_timeout_sec", 1.5))
        if not math.isfinite(self.driver_lock_timeout_sec) or self.driver_lock_timeout_sec < 0:
            raise ValueError("head_tracker.driver_lock_timeout_sec 必须是有限非负数")
        self._previous_face: tuple[tuple[float, float], float, int] | None = None

        model_path = resolve_path(cfg.get("model_path", "weights/face_landmarker.task"))
        try:
            model_bytes = model_path.read_bytes()
        except FileNotFoundError as error:
            raise FileNotFoundError(f"找不到 MediaPipe Face Landmarker 权重：{model_path}") from error

        # 使用 Python 读取权重，避免 Windows 本地路径编码影响原生库。
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._video_mode = running_mode == "video"
        self._last_timestamp_ms: int | None = None
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO if self._video_mode else vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=float(cfg.get("min_face_detection_confidence", 0.5)),
            min_face_presence_confidence=float(cfg.get("min_face_presence_confidence", 0.5)),
            min_tracking_confidence=float(cfg.get("min_tracking_confidence", 0.5)),
            output_facial_transformation_matrixes=cfg.get("output_facial_transformation_matrixes", True),
            output_face_blendshapes=cfg.get("output_face_blendshapes", False),
        )
        self._landmarker: vision.FaceLandmarker | None = vision.FaceLandmarker.create_from_options(
            options
        )

    def detect(
        self, frame: NDArray[np.uint8], timestamp_ms: int | None = None
    ) -> FaceLandmarkerRawResult:
        """检测一帧 BGR 图像，并为视频模式修正重复或回退的时间戳。"""
        landmarker = self._landmarker
        if landmarker is None:
            raise RuntimeError("MediaPipe Face Landmarker 已关闭")
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        ts_ms = int(time.perf_counter() * 1000) if timestamp_ms is None else timestamp_ms
        if self._video_mode:
            if self._last_timestamp_ms is not None and ts_ms <= self._last_timestamp_ms:
                ts_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts_ms
            result = landmarker.detect_for_video(image, ts_ms)
        else:
            result = landmarker.detect(image)
        return self._select_driver_face(result, frame.shape[:2], ts_ms)

    def _select_driver_face(
        self, result: Any, shape: tuple[int, int], timestamp_ms: int
    ) -> FaceLandmarkerRawResult:
        previous = self._previous_face
        if previous is not None and not 0 <= timestamp_ms - previous[2] <= 1000 * self.driver_lock_timeout_sec:
            self.reset()
            previous = None

        height, width = shape
        x1, y1, x2, y2 = self.driver_roi
        left, top, right, bottom = x1 * width, y1 * height, x2 * width, y2 * height
        roi_center = ((left + right) / 2, (top + bottom) / 2)
        roi_diagonal = math.hypot(right - left, bottom - top)
        roi_area = (right - left) * (bottom - top)
        frame_size = np.array([width, height], dtype=np.float32)
        boxes = {}
        selected = None
        best_score = -math.inf
        for index, landmarks in enumerate(result.face_landmarks):
            if len(landmarks) != 478:
                raise ValueError(f"Face Landmarker 权重应输出 478 个关键点，收到：{len(landmarks)}")
            normalized = np.array([(point.x, point.y, point.z) for point in landmarks], dtype=np.float32)
            pixels = normalized[:, :2] * frame_size
            box = _landmark_box(pixels, margin=0.10)
            if box is None or (clipped := _clip_box(box, width, height)) is None:
                continue
            boxes[index] = clipped
            low, high = pixels.min(axis=0), pixels.max(axis=0)
            cx, cy = (low + high) / 2
            if not (left <= cx <= right and top <= cy <= bottom):
                continue

            face_center = (float(cx), float(cy))
            face_width, face_height = map(float, high - low)
            area = min(face_width * face_height / roi_area, 1.0)
            score = 0.35 * math.sqrt(area) - math.dist(face_center, roi_center) / roi_diagonal
            if previous is not None:
                previous_center, previous_width, _ = previous
                score += max(0.0, 1 - math.dist(face_center, previous_center) / (2 * previous_width))
            if score > best_score:
                best_score = score
                selected = (index, normalized, pixels, face_center, face_width)

        if selected is None:
            return FaceLandmarkerRawResult(detected=False, other_face_bboxes=tuple(boxes.values()))

        selected_idx, landmarks_norm, landmarks_2d, face_center, face_width = selected
        self._previous_face = (face_center, max(1.0, face_width), timestamp_ms)
        del boxes[selected_idx]
        matrices = result.facial_transformation_matrixes
        return FaceLandmarkerRawResult(
            detected=True,
            landmarks_2d=landmarks_2d,
            landmarks_norm=landmarks_norm,
            mp_transform_matrix=(
                np.asarray(matrices[selected_idx], dtype=np.float64)
                if matrices is not None and selected_idx < len(matrices) else None
            ),
            other_face_bboxes=tuple(boxes.values()),
        )

    def reset(self) -> None:
        """清除主驾人脸记忆，保留模型和视频时间戳。"""
        self._previous_face = None

    def close(self) -> None:
        """释放 MediaPipe 原生资源。"""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> FaceLandmarkerDetector:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
