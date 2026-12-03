"""读取 Smart-DMS 的运行参数、相机内参和环境变量。"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import dotenv
import numpy as np
import yaml
from numpy.typing import NDArray

from .logger import get_logger

__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_PARAMS_PATH",
    "DEFAULT_INTRINSICS_PATH",
    "DEFAULT_ENV_PATH",
    "CameraIntrinsics",
    "resolve_path",
    "load_yaml",
    "load_params",
    "get_module_config",
    "is_module_enabled",
    "load_camera_intrinsics",
    "load_env",
    "get_env",
]

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_PARAMS_PATH: Path = PROJECT_ROOT / "configs" / "params.yaml"
DEFAULT_INTRINSICS_PATH: Path = PROJECT_ROOT / "configs" / "camera_intrinsics.yaml"
DEFAULT_ENV_PATH: Path = PROJECT_ROOT / ".env"


def resolve_path(path: str | Path, *, base: Path = PROJECT_ROOT) -> Path:
    """展开用户目录，并基于指定目录解析相对路径。"""
    expanded_path = Path(path).expanduser()
    if expanded_path.is_absolute():
        return expanded_path
    return (base / expanded_path).resolve()


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """读取 UTF-8 YAML 映射，空文件返回空字典。"""
    yaml_path = resolve_path(path)
    with yaml_path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 顶层必须是映射（{yaml_path}）")
    return data


def load_params(path: str | Path | None = None) -> Dict[str, Any]:
    """读取全局模块参数。"""
    return load_yaml(DEFAULT_PARAMS_PATH if path is None else path)


def get_module_config(
    module_name: str,
    params: Mapping[str, Any] | None = None,
    *,
    path: str | Path | None = None,
) -> Dict[str, Any]:
    """返回指定模块配置的浅拷贝，缺失或空值返回空字典。"""
    if params is None:
        params = load_params(path)
    section = params.get(module_name)
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        raise ValueError(f"模块 {module_name!r} 的配置必须是映射")
    return dict(section)


def is_module_enabled(
    module_name: str,
    params: Mapping[str, Any] | None = None,
    *,
    default: bool = False,
    path: str | Path | None = None,
) -> bool:
    """读取模块布尔开关，缺少 enabled 字段时使用默认值。"""
    enabled = get_module_config(module_name, params, path=path).get("enabled", default)
    if not isinstance(enabled, bool):
        raise ValueError(f"模块 {module_name!r} 的 enabled 必须是布尔值")
    return enabled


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


def _finite_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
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
    if (
        isinstance(frame_width, bool)
        or isinstance(frame_height, bool)
        or frame_width <= 0
        or frame_height <= 0
    ):
        raise ValueError("帧宽和帧高必须大于 0")

    config_path = resolve_path(DEFAULT_INTRINSICS_PATH if path is None else path)
    try:
        data = load_yaml(config_path)
        if data.get("calibrated") is not False:
            return _parse_calibrated_intrinsics(data, frame_width, frame_height)
    except FileNotFoundError:
        get_logger(__name__).info("未找到相机标定文件（%s），使用估算内参", config_path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        reason = str(error).partition("\n")[0]
        get_logger(__name__).warning("相机标定参数不可用（%s），使用估算内参：%s", config_path, reason)
    else:
        get_logger(__name__).info("相机尚未标定（%s），使用估算内参", config_path)

    focal_length = float(frame_width)
    return CameraIntrinsics(
        camera_matrix=_camera_matrix(
            focal_length, focal_length, frame_width / 2.0, frame_height / 2.0
        ),
        dist_coeffs=np.zeros(5, dtype=np.float64),
        image_width=frame_width,
        image_height=frame_height,
        calibrated=False,
    )


def load_env(path: str | Path | None = None, *, override: bool = False) -> bool:
    """从指定 .env 文件加载环境变量，文件不存在时返回 False。"""
    env_path = resolve_path(DEFAULT_ENV_PATH if path is None else path)
    if not env_path.is_file():
        return False
    return dotenv.load_dotenv(dotenv_path=env_path, override=override)


def get_env(key: str, default: str | None = None) -> str | None:
    """读取环境变量，保留显式设置的空字符串。"""
    return os.getenv(key, default)
