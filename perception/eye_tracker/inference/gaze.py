"""对主流程提供的人脸裁剪执行 L2CS-Net ONNX CPU 推理。"""

from __future__ import annotations

from collections.abc import Mapping
from math import cos, radians, sin
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from utils import resolve_path

_RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_ANGLE_BINS = np.arange(90, dtype=np.float32) * 4 - 180
_EMPTY_RESULT = dict.fromkeys((
    "ear_left", "ear_right", "ear_avg", "mar", "blink_rate", "perclos",
    "eye_closed_prob", "yawn_prob", "gaze_yaw_deg", "gaze_pitch_deg",
    "gaze_vector_3d", "is_fatigued", "is_distracted",
))


def _prepare_face(face: NDArray[np.uint8]) -> NDArray[np.float32]:
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    cropped = cv2.resize(rgb, (224, 224))
    # 分轴缩放保留原 Pillow 双线性上采样每一轴的像素舍入。
    horizontal = cv2.resize(cropped, (448, 224), interpolation=cv2.INTER_LINEAR_EXACT)
    resized = cv2.resize(horizontal, (448, 448), interpolation=cv2.INTER_LINEAR_EXACT)
    normalized = (resized.astype(np.float32) / 255.0 - _RGB_MEAN) / _RGB_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def _decode_angle(logits: NDArray[np.float32]) -> float:
    weights = np.exp(logits - logits.max())
    return float((weights @ _ANGLE_BINS) / weights.sum())


class EyeTracker:
    """复用 head_tracker 的人脸框，输出相机坐标系中的视线方向。"""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        cfg = {} if config is None else config
        model_path = resolve_path(cfg.get("model_path", "weights/l2cs_gaze360.onnx"))
        if not model_path.is_file():
            raise FileNotFoundError(f"找不到 L2CS-Net ONNX 权重：{model_path}")

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(cfg.get("intra_op_num_threads", 0))
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def run(
        self,
        frame: NDArray[np.uint8],
        head: Mapping[str, Any] | None,
        profile: Any = None,
    ) -> dict[str, Any]:
        """估计未校准的单帧视线，保留 profile 供后续个性化模块使用。"""
        session = self._session
        if session is None:
            raise RuntimeError("眼部追踪器已关闭")

        result = {**_EMPTY_RESULT, "gaze_target": "unknown"}
        bbox = head.get("face_bbox") if head and head.get("detected", True) else None
        if bbox is None:
            return result

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x1 >= x2 or y1 >= y2:
            return result

        yaw_logits, pitch_logits = session.run(
            ["yaw_logits", "pitch_logits"], {"face": _prepare_face(frame[y1:y2, x1:x2])}
        )
        if not (np.isfinite(yaw_logits).all() and np.isfinite(pitch_logits).all()):
            return result

        yaw_deg = _decode_angle(yaw_logits[0])
        pitch_deg = _decode_angle(pitch_logits[0])
        yaw, pitch = radians(yaw_deg), radians(pitch_deg)
        result.update(
            gaze_yaw_deg=yaw_deg,
            gaze_pitch_deg=pitch_deg,
            gaze_vector_3d=(-sin(yaw) * cos(pitch), -sin(pitch), -cos(yaw) * cos(pitch)),
        )
        return result

    def close(self) -> None:
        """释放 ONNX Runtime 会话。"""
        self._session = None
