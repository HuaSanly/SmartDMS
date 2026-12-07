"""加载相机内参，并使用预计算映射表矫正镜头畸变。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

from utils import PROJECT_ROOT, get_logger, load_yaml, resolve_path

__all__ = [
    "DEFAULT_INTRINSICS_PATH",
    "CameraIntrinsics",
    "Undistorter",
    "get_frame_intrinsics",
    "load_camera_intrinsics",
]

DEFAULT_INTRINSICS_PATH: Path = PROJECT_ROOT / "configs" / "camera_intrinsics.yaml"
logger = get_logger(__name__)


@dataclass(frozen=True)
class CameraIntrinsics:
    """相机内参和畸变系数，矩阵形状为 (3, 3)，系数形状为 (5,)。"""

    camera_matrix: NDArray[np.float64]
    dist_coeffs: NDArray[np.float64]
    image_width: int
    image_height: int
    calibrated: bool


def _camera_matrix(fx: float, fy: float, cx: float, cy: float) -> NDArray[np.float64]:
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def get_frame_intrinsics(
    width: int, height: int, intrinsics: CameraIntrinsics | None = None
) -> CameraIntrinsics:
    """使用尺寸匹配的有效内参，缺失或不匹配时按帧尺寸估算。"""
    if intrinsics is not None and (width, height) == (
        intrinsics.image_width, intrinsics.image_height
    ):
        return intrinsics
    focal_length = float(width)
    return CameraIntrinsics(
        camera_matrix=_camera_matrix(focal_length, focal_length, width / 2.0, height / 2.0),
        dist_coeffs=np.zeros(5, dtype=np.float64),
        image_width=width,
        image_height=height,
        calibrated=False,
    )


def _finite_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} 必须是有限实数")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{field} 必须是有限实数") from None
    if not math.isfinite(number):
        raise ValueError(f"{field} 必须是有限实数")
    return number


def _parse_calibrated_intrinsics(
    data: Mapping[str, Any], frame_width: int, frame_height: int
) -> CameraIntrinsics:
    if data.get("calibrated") is not True:
        raise ValueError("calibrated 必须是布尔值")

    image_size = data.get("image_size")
    if not isinstance(image_size, Mapping):
        raise ValueError("缺少有效的 image_size")
    width = image_size.get("width")
    height = image_size.get("height")
    if isinstance(width, bool) or isinstance(height, bool):
        raise ValueError("image_size 的宽高必须是像素数")
    if width != frame_width or height != frame_height:
        raise ValueError(f"标定分辨率 {width}×{height} 与当前帧 {frame_width}×{frame_height} 不匹配")

    intrinsics = data.get("intrinsics")
    if not isinstance(intrinsics, Mapping):
        raise ValueError("缺少有效的 intrinsics")
    fx = _finite_float(intrinsics.get("fx"), "intrinsics.fx")
    fy = _finite_float(intrinsics.get("fy"), "intrinsics.fy")
    if fx <= 0 or fy <= 0:
        raise ValueError("intrinsics.fx 和 intrinsics.fy 必须大于 0")
    cx = _finite_float(intrinsics.get("cx"), "intrinsics.cx")
    cy = _finite_float(intrinsics.get("cy"), "intrinsics.cy")

    coefficients = data.get("distortion_coefficients")
    if not isinstance(coefficients, list) or len(coefficients) != 5:
        raise ValueError("distortion_coefficients 必须包含 5 个有限实数")
    dist_coeffs = np.array(
        [
            _finite_float(value, f"distortion_coefficients[{index}]")
            for index, value in enumerate(coefficients)
        ],
        dtype=np.float64,
    )
    return CameraIntrinsics(
        camera_matrix=_camera_matrix(fx, fy, cx, cy),
        dist_coeffs=dist_coeffs,
        image_width=frame_width,
        image_height=frame_height,
        calibrated=True,
    )


def load_camera_intrinsics(
    frame_width: int, frame_height: int, path: str | Path | None = None
) -> CameraIntrinsics:
    """读取与当前帧分辨率匹配的标定参数，或根据帧尺寸估算。"""
    if not all(
        isinstance(size, Integral) and not isinstance(size, bool) and size > 0
        for size in (frame_width, frame_height)
    ):
        raise ValueError("帧宽和帧高必须是正整数")

    config_path = resolve_path(DEFAULT_INTRINSICS_PATH if path is None else path)
    try:
        data = load_yaml(config_path)
        if data.get("calibrated") is not False:
            return _parse_calibrated_intrinsics(data, frame_width, frame_height)
    except FileNotFoundError:
        logger.info("未找到相机标定文件（%s），使用估算内参", config_path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        reason = str(error).partition("\n")[0]
        logger.warning("相机标定参数不可用（%s），使用估算内参：%s", config_path, reason)
    else:
        logger.info("相机尚未标定（%s），使用估算内参", config_path)

    return get_frame_intrinsics(frame_width, frame_height)


class Undistorter:
    """为固定帧尺寸预计算畸变矫正映射，逐帧重用。"""

    def __init__(self, intrinsics: CameraIntrinsics, *, alpha: float = 0.0) -> None:
        alpha = _finite_float(alpha, "alpha")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha 必须在 [0.0, 1.0] 范围内")

        self.enabled = False
        self.effective_intrinsics = intrinsics
        self._map1 = self._map2 = None
        self._warned_size_mismatch = False
        if not intrinsics.calibrated or not np.any(np.abs(intrinsics.dist_coeffs) > 1e-12):
            return

        width, height = intrinsics.image_width, intrinsics.image_height
        size = (width, height)
        matrix, dist = intrinsics.camera_matrix, intrinsics.dist_coeffs
        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(matrix, dist, size, alpha, size)
        self._map1, self._map2 = cv2.initUndistortRectifyMap(
            matrix, dist, None, new_camera_matrix, size, cv2.CV_16SC2
        )
        self.effective_intrinsics = CameraIntrinsics(
            camera_matrix=new_camera_matrix.astype(np.float64),
            dist_coeffs=np.zeros(5, dtype=np.float64),
            image_width=width,
            image_height=height,
            calibrated=True,
        )
        self.enabled = True

    def apply(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """矫正当前帧，停用时直接返回原始数组。"""
        if not self.enabled:
            return frame

        height, width = frame.shape[:2]
        expected = self.effective_intrinsics
        if (width, height) != (expected.image_width, expected.image_height):
            if not self._warned_size_mismatch:
                logger.warning(
                    "帧尺寸 %dx%d 与畸变矫正映射 %dx%d 不匹配，跳过矫正",
                    width,
                    height,
                    expected.image_width,
                    expected.image_height,
                )
                self._warned_size_mismatch = True
            return frame

        return cv2.remap(frame, self._map1, self._map2, cv2.INTER_LINEAR)
