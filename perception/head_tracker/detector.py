"""将 MediaPipe 人脸检测结果转换为管线使用的数组。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from utils import resolve_path

__all__ = ["FaceLandmarkerDetector", "FaceLandmarkerRawResult"]


@dataclass(frozen=True)
class FaceLandmarkerRawResult:
    """单张人脸的原图像素点、归一化坐标与 MediaPipe 变换矩阵。"""

    detected: bool
    landmarks_2d: NDArray[np.float32] | None = None
    landmarks_norm: NDArray[np.float32] | None = None
    mp_transform_matrix: NDArray[np.float64] | None = None


class FaceLandmarkerDetector:
    """同步运行 MediaPipe Face Landmarker，使用结果中的第一张人脸。"""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        cfg = config if config is not None else {}
        running_mode = cfg.get("running_mode", "video")
        if running_mode not in ("video", "image"):
            raise ValueError(f"head_tracker.running_mode 必须是 video 或 image，收到：{running_mode!r}")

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
            num_faces=int(cfg.get("num_faces", 1)),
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

        if self._video_mode:
            ts_ms = int(time.perf_counter() * 1000) if timestamp_ms is None else timestamp_ms
            if self._last_timestamp_ms is not None and ts_ms <= self._last_timestamp_ms:
                ts_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts_ms
            result = landmarker.detect_for_video(image, ts_ms)
        else:
            result = landmarker.detect(image)

        if not result.face_landmarks:
            return FaceLandmarkerRawResult(detected=False)

        landmarks = result.face_landmarks[0]
        if len(landmarks) != 478:
            raise ValueError(f"Face Landmarker 权重应输出 478 个关键点，收到：{len(landmarks)}")
        landmarks_norm = np.array(
            [(point.x, point.y, point.z) for point in landmarks], dtype=np.float32
        )
        height, width = frame.shape[:2]
        landmarks_2d = landmarks_norm[:, :2] * np.array([width, height], dtype=np.float32)
        matrices = result.facial_transformation_matrixes
        return FaceLandmarkerRawResult(
            detected=True,
            landmarks_2d=landmarks_2d,
            landmarks_norm=landmarks_norm,
            mp_transform_matrix=np.asarray(matrices[0], dtype=np.float64) if matrices else None,
        )

    def close(self) -> None:
        """释放 MediaPipe 原生资源。"""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> FaceLandmarkerDetector:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
