"""对主流程提供的人脸裁剪执行 L2CS-Net ONNX 推理（支持 CUDA GPU 与 CPU 自动回退）。"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from math import cos, hypot, isfinite, log, radians, sin
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from utils import get_logger, resolve_path

from .eye_state import EyeState, _profile_value
from .gaze_zone import GazeZones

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
    "gaze_pitch_down_deg", "gaze_yaw_rel_deg", "gaze_pitch_rel_deg",
    "eye_in_head_yaw_deg", "eye_in_head_pitch_deg", "gaze_origin_2d",
))


def _prepare_face(face: NDArray[np.uint8]) -> NDArray[np.float32]:
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    cropped = cv2.resize(rgb, (224, 224))
    # 分轴缩放保留原 Pillow 双线性上采样每一轴的像素舍入。
    horizontal = cv2.resize(cropped, (448, 224), interpolation=cv2.INTER_LINEAR_EXACT)
    resized = cv2.resize(horizontal, (448, 448), interpolation=cv2.INTER_LINEAR_EXACT)
    normalized = (resized.astype(np.float32) / 255.0 - _RGB_MEAN) / _RGB_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def _decode_angle(logits: NDArray[np.float32]) -> tuple[float, float]:
    weights = np.exp(logits - logits.max())
    probabilities = weights / weights.sum()
    nonzero = probabilities[probabilities > 0]
    confidence = 1.0 + float(nonzero @ np.log(nonzero)) / log(len(_ANGLE_BINS))
    return float(probabilities @ _ANGLE_BINS), min(1.0, max(0.0, confidence))


def _number(value: Any) -> float | None:
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if isfinite(value) else None


def _relative(angle: float, base: Any, default: float, sign: int = 1) -> float:
    baseline = _number(base)
    return sign * ((angle - (default if baseline is None else baseline) + 180) % 360 - 180)


def _gaze_origin(head: Mapping[str, Any]) -> tuple[float, float] | None:
    points = np.asarray(head.get("landmarks_2d"))
    if points.ndim == 2 and points.shape[1] == 2 and len(points) > 473:
        irises = points[[468, 473]]
        if np.isfinite(irises).all():
            return tuple(map(float, irises.mean(axis=0)))
    rois = head.get("roi_bboxes") or {}
    boxes = [rois.get(side) for side in ("left_eye", "right_eye")]
    if all(box is not None for box in boxes):
        return tuple(map(float, np.asarray(boxes).reshape(4, 2).mean(axis=0)))
    return None


@dataclass(frozen=True)
class GazeGating:
    """视线质量阈值及无个体基线时的角度参考。"""

    min_model_conf: float = 0.35
    max_head_yaw_deg: float = 45.0
    max_head_pitch_down_deg: float = 38.0
    min_face_width_px: float = 52
    yaw_sign: int = 1
    primary_eye: str = "either"
    gaze_yaw_base: float = 0.0
    gaze_pitch_base: float = 0.0
    head_yaw_base: float = 0.0
    head_pitch_base: float = 0.0
    head_pitch_sign: int = 1
    saccade_speed_deg_sec: float = 100.0

    def __post_init__(self) -> None:
        if not (
            0 <= self.min_model_conf <= 1
            and 0 < self.max_head_yaw_deg <= 180
            and 0 < self.max_head_pitch_down_deg <= 180
            and isfinite(self.min_face_width_px) and self.min_face_width_px > 0
            and self.yaw_sign in (-1, 1) and self.head_pitch_sign in (-1, 1)
            and self.primary_eye in ("either", "left", "right", "both")
            and all(map(isfinite, (self.gaze_yaw_base, self.gaze_pitch_base, self.head_yaw_base,
                                   self.head_pitch_base, self.saccade_speed_deg_sec)))
            and self.saccade_speed_deg_sec > 0
        ):
            raise ValueError("eye_tracker.gaze_gating 中的质量阈值或角度基线无效")

    def occluded(self, hint: Mapping[str, Any]) -> bool:
        left, right = bool(hint.get("left_eye")), bool(hint.get("right_eye"))
        return (left and right or left and self.primary_eye in ("left", "either")
                or right and self.primary_eye in ("right", "either"))


class EyeTracker:
    """复用头部追踪的关键点和人脸框，输出开合指标和视线方向。"""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        cfg = {} if config is None else config
        self._eye_state = EyeState(cfg.get("eye_state") or {})
        self._gating = GazeGating(**(cfg.get("gaze_gating") or {}))
        self._zones = GazeZones(**(cfg.get("gaze_zones") or {}))
        self._gaze_smooth = cfg.get("gaze_smooth", True)
        self._previous_gaze: tuple[float, float, float] | None = None
        self._previous_valid_gaze: tuple[float, float, float] | None = None
        self._gaze_context: tuple[Any, ...] | None = None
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
        occlusion_hint: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """计算眼部状态；timestamp 为主流程提供的帧时间（秒）。"""
        if self._closed:
            raise RuntimeError("眼部追踪器已关闭")

        now = time.monotonic() if timestamp is None else timestamp
        context = tuple(_profile_value(profile, name) for name in (
            "user_id", "yaw_base", "pitch_base", "gaze_yaw_base", "gaze_pitch_base",
        ))
        previous_gaze = self._previous_gaze if self._gaze_context == context else None
        previous_valid = self._previous_valid_gaze if self._gaze_context == context else None
        self._gaze_context = context
        self._previous_gaze = self._previous_valid_gaze = None
        result = dict(_EMPTY_RESULT, gaze_target="unknown", gaze_valid=False, gaze_confidence=0.0,
                      gaze_model_conf=0.0, gaze_invalid_reason="gaze_unavailable", gaze_dynamics="unknown")
        valid_head = head if head and head.get("detected", True) else {}
        hint = occlusion_hint or {}
        result.update(self._eye_state.measure(valid_head.get("landmarks_2d"), profile, timestamp, hint))
        result["gaze_origin_2d"] = _gaze_origin(valid_head)
        gating = self._gating
        angles = valid_head.get("euler_angles") or {}
        head_yaw, head_pitch = _number(angles.get("yaw")), _number(angles.get("pitch"))
        reason = None
        if result["eyes_closed"] is True:
            reason = "eyes_closed"
        elif gating.occluded(hint):
            reason = "eye_occluded"

        session = self._session
        bbox = valid_head.get("face_bbox")
        if session is None or bbox is None:
            result["gaze_invalid_reason"] = reason or ("gaze_disabled" if session is None else "no_face")
            return result

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x1 >= x2 or y1 >= y2:
            result["gaze_invalid_reason"] = reason or "no_face"
            return result
        face_width = x2 - x1
        if reason is None:
            if face_width < gating.min_face_width_px:
                reason = "face_too_small"
            elif (abs(head_yaw or 0.0) > gating.max_head_yaw_deg
                  or (head_pitch or 0.0) > gating.max_head_pitch_down_deg):
                reason = "extreme_head_pose"
            elif result["gaze_origin_2d"] is None:
                reason = "eye_roi_missing"
        result["gaze_invalid_reason"] = reason or "gaze_unavailable"

        try:
            yaw_logits, pitch_logits = session.run(
                ["yaw_logits", "pitch_logits"], {"face": _prepare_face(frame[y1:y2, x1:x2])}
            )
            if not (np.isfinite(yaw_logits).all() and np.isfinite(pitch_logits).all()):
                return result
            yaw_deg, yaw_conf = _decode_angle(yaw_logits[0])
            pitch_deg, pitch_conf = _decode_angle(pitch_logits[0])
        except Exception:
            logger.exception("视线推理失败，返回本帧眼部开合结果")
            return result

        model_conf = min(yaw_conf, pitch_conf)
        if reason is None and model_conf < gating.min_model_conf:
            reason = "low_conf"
        valid = reason is None
        if self._gaze_smooth and isfinite(now):
            previous = previous_valid if valid else previous_gaze
            if previous is not None:
                previous_time, previous_yaw, previous_pitch = previous
                if 0 <= now - previous_time <= self._eye_state.max_gap_sec:
                    yaw_change = (yaw_deg - previous_yaw + 180) % 360 - 180
                    pitch_change = pitch_deg - previous_pitch
                    weight = 0.30 + 0.55 * min(hypot(yaw_change, pitch_change) / 15.0, 1.0)
                    yaw_deg = (previous_yaw + weight * yaw_change + 180) % 360 - 180
                    pitch_deg = previous_pitch + weight * pitch_change
            self._previous_gaze = (now, yaw_deg, pitch_deg)
        yaw, pitch = radians(yaw_deg), radians(pitch_deg)
        pitch_down = -pitch_deg
        yaw_rel = _relative(yaw_deg, _profile_value(profile, "gaze_yaw_base"),
                            gating.gaze_yaw_base, gating.yaw_sign)
        pitch_rel = _relative(pitch_down, _profile_value(profile, "gaze_pitch_base"), gating.gaze_pitch_base)
        head_yaw_rel = None if head_yaw is None else _relative(
            head_yaw, _profile_value(profile, "yaw_base"), gating.head_yaw_base, gating.yaw_sign)
        head_pitch_rel = None if head_pitch is None else _relative(
            head_pitch, _profile_value(profile, "pitch_base"), gating.head_pitch_base, gating.head_pitch_sign)
        dynamics = "unknown"
        if valid and isfinite(now):
            if previous_valid is not None:
                previous_time, previous_yaw, previous_pitch = previous_valid
                dt = now - previous_time
                if 0 < dt <= self._eye_state.max_gap_sec:
                    speed = hypot(_relative(yaw_deg, previous_yaw, 0.0), pitch_deg - previous_pitch) / dt
                    dynamics = "saccade" if speed >= gating.saccade_speed_deg_sec else "fixation"
            self._previous_valid_gaze = (now, yaw_deg, pitch_deg)

        pose_weight = 1 - 0.35 * min(1.0, max(abs(head_yaw or 0.0) / gating.max_head_yaw_deg,
                                              max(0.0, head_pitch or 0.0) / gating.max_head_pitch_down_deg))
        size_weight = min(1.0, 0.7 + 0.3 * (face_width / gating.min_face_width_px - 1))
        result.update(
            gaze_yaw_deg=yaw_deg,
            gaze_pitch_deg=pitch_deg,
            gaze_vector_3d=(-sin(yaw) * cos(pitch), -sin(pitch), -cos(yaw) * cos(pitch)),
            gaze_pitch_down_deg=pitch_down,
            gaze_yaw_rel_deg=yaw_rel,
            gaze_pitch_rel_deg=pitch_rel,
            eye_in_head_yaw_deg=None if head_yaw_rel is None else _relative(yaw_rel, head_yaw_rel, 0.0),
            eye_in_head_pitch_deg=None if head_pitch_rel is None else pitch_rel - head_pitch_rel,
            gaze_valid=valid,
            gaze_model_conf=model_conf,
            gaze_confidence=model_conf * pose_weight * size_weight if valid else 0.0,
            gaze_invalid_reason=reason,
            gaze_target=self._zones.classify(yaw_rel, pitch_rel, valid=valid),
            gaze_dynamics=dynamics,
        )
        return result

    def apply_occlusion(
        self, result: dict[str, Any], timestamp: float, hint: Mapping[str, bool], *, eyes_unreliable: bool = False,
    ) -> None:
        """用行为模块的同帧反馈撤销可能已计入的错误观测。"""
        left, right = bool(hint.get("left_eye")), bool(hint.get("right_eye"))
        if hint.get("mouth"):
            result["mar"] = None
        if left or right or eyes_unreliable:
            count, rate, perclos = self._eye_state.discard_current(
                timestamp, left=left or eyes_unreliable, right=right or eyes_unreliable,
            )
            result.update(eyes_closed=None, eye_occluded=result["eye_occluded"] or left or right,
                          blink_count=count, blink_rate=rate, perclos=perclos)
            if left or eyes_unreliable:
                result["left_eye_closed"] = None
            if right or eyes_unreliable:
                result["right_eye_closed"] = None
            if self._gating.occluded(hint) or result["gaze_invalid_reason"] == "eyes_closed":
                self._previous_valid_gaze = None
                reason = "eye_occluded" if left or right else "drinking_head_back"
                result.update(gaze_valid=False, gaze_confidence=0.0, gaze_target="unknown",
                              gaze_invalid_reason=reason, gaze_dynamics="unknown")

    def reset(self) -> None:
        """清除当前驾驶员的眼部时间窗口和视线历史。"""
        self._eye_state.reset()
        self._previous_gaze = None
        self._previous_valid_gaze = None
        self._gaze_context = None

    def close(self) -> None:
        """释放 ONNX Runtime 会话。"""
        self._session = None
        self._closed = True
        self.reset()
