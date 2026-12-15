"""对主流程提供的人脸裁剪执行 L2CS-Net ONNX 推理（支持 CUDA GPU 与 CPU 自动回退）。"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Mapping
from math import cos, hypot, isfinite, radians, sin
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from utils import get_logger, resolve_path

from .eye_state import EyeState

logger = get_logger(__name__)

_CUDA_DLL_HANDLES: list[object] = []


def _register_cuda_dll_dirs() -> None:
    """在 Windows 上注册 pip 安装的 nvidia/*/bin 目录，确保 cuDNN 9 子库可被动态加载。"""
    if os.name != "nt":
        return
    candidates: list[Path] = []
    custom = os.environ.get("SMARTDMS_CUDA_DLL_DIR")
    if custom:
        candidates.append(Path(custom))
    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if nvidia_root.is_dir():
        candidates.extend(sorted(p for p in nvidia_root.glob("*/bin") if p.is_dir()))
    current_path = os.environ.get("PATH", "")
    existing = {entry.lower() for entry in current_path.split(os.pathsep) if entry}
    added: list[str] = []
    for directory in candidates:
        if not directory.is_dir():
            continue
        resolved = str(directory.resolve())
        if hasattr(os, "add_dll_directory"):
            try:
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(resolved))
            except OSError:
                pass
        if resolved.lower() not in existing:
            added.append(resolved)
            existing.add(resolved.lower())
    if added:
        os.environ["PATH"] = (
            os.pathsep.join([*added, current_path]) if current_path else os.pathsep.join(added)
        )

_RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_ANGLE_BINS = np.arange(90, dtype=np.float32) * 4 - 180
_EMPTY_RESULT = dict.fromkeys((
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
    """复用头部追踪的关键点和人脸框，输出开合指标和视线方向。"""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        cfg = {} if config is None else config
        self._eye_state = EyeState(cfg.get("eye_state") or {})
        self._gaze_smooth = cfg.get("gaze_smooth", True)
        self._previous_gaze: tuple[float, float, float] | None = None
        self._closed = False
        self._session = None
        self.onnx_device: str | None = None
        if not cfg.get("gaze_enabled", True):
            return

        onnx_device = str(cfg.get("onnx_device", "auto")).lower()
        if onnx_device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"eye_tracker.onnx_device 必须是 auto / cuda / cpu，收到：{onnx_device!r}")

        model_path = resolve_path(cfg.get("model_path", "weights/l2cs_gaze360.onnx"))
        if not model_path.is_file():
            raise FileNotFoundError(f"找不到 L2CS-Net ONNX 权重：{model_path}")

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(cfg.get("intra_op_num_threads", 0))

        available = ort.get_available_providers()
        if onnx_device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
            _register_cuda_dll_dirs()
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls(directory=os.environ.get("SMARTDMS_CUDA_DLL_DIR"))
            try:
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=options,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                if "CUDAExecutionProvider" in session.get_providers():
                    self._session = session
                    self.onnx_device = "cuda"
                    return
            except Exception as error:
                logger.warning("视线推理 CUDA 初始化失败，将回退到 CPU：%s", error)
        elif onnx_device == "cuda":
            logger.warning("当前环境不支持 CUDAExecutionProvider，视线推理回退到 CPU")

        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.onnx_device = "cpu"

    def run(
        self,
        frame: NDArray[np.uint8],
        head: Mapping[str, Any] | None,
        profile: Any = None,
        *,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """计算眼部状态；timestamp 为主流程提供的帧时间（秒）。"""
        if self._closed:
            raise RuntimeError("眼部追踪器已关闭")

        now = time.monotonic() if timestamp is None else timestamp
        previous_gaze = self._previous_gaze
        self._previous_gaze = None
        result = {**_EMPTY_RESULT, "gaze_target": "unknown"}
        valid_head = head if head and head.get("detected", True) else {}
        result.update(self._eye_state.measure(valid_head.get("landmarks_2d"), profile, timestamp))

        session = self._session
        bbox = valid_head.get("face_bbox")
        if session is None or bbox is None:
            return result

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x1 >= x2 or y1 >= y2:
            return result

        try:
            yaw_logits, pitch_logits = session.run(
                ["yaw_logits", "pitch_logits"], {"face": _prepare_face(frame[y1:y2, x1:x2])}
            )
            if not (np.isfinite(yaw_logits).all() and np.isfinite(pitch_logits).all()):
                return result
            yaw_deg = _decode_angle(yaw_logits[0])
            pitch_deg = _decode_angle(pitch_logits[0])
        except Exception:
            logger.exception("视线推理失败，返回本帧眼部开合结果")
            return result

        if self._gaze_smooth and isfinite(now):
            if previous_gaze is not None:
                previous_time, previous_yaw, previous_pitch = previous_gaze
                if 0 <= now - previous_time <= self._eye_state.max_gap_sec:
                    yaw_change = (yaw_deg - previous_yaw + 180) % 360 - 180
                    pitch_change = pitch_deg - previous_pitch
                    weight = 0.30 + 0.55 * min(hypot(yaw_change, pitch_change) / 15.0, 1.0)
                    yaw_deg = (previous_yaw + weight * yaw_change + 180) % 360 - 180
                    pitch_deg = previous_pitch + weight * pitch_change
            self._previous_gaze = (now, yaw_deg, pitch_deg)
        yaw, pitch = radians(yaw_deg), radians(pitch_deg)
        result.update(
            gaze_yaw_deg=yaw_deg,
            gaze_pitch_deg=pitch_deg,
            gaze_vector_3d=(-sin(yaw) * cos(pitch), -sin(pitch), -cos(yaw) * cos(pitch)),
        )
        return result

    def reset(self) -> None:
        """清除当前驾驶员的眼部时间窗口和视线历史。"""
        self._eye_state.reset()
        self._previous_gaze = None

    def close(self) -> None:
        """释放 ONNX Runtime 会话。"""
        self._session = None
        self._closed = True
        self.reset()
