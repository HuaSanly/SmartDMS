"""Smart-DMS 公共工具，提供统一的配置读取和日志接口。"""

from .config import (
    DEFAULT_ENV_PATH,
    DEFAULT_INTRINSICS_PATH,
    DEFAULT_PARAMS_PATH,
    PROJECT_ROOT,
    CameraIntrinsics,
    get_env,
    get_module_config,
    is_module_enabled,
    load_camera_intrinsics,
    load_env,
    load_params,
    load_yaml,
    resolve_path,
)
from .logger import LOGGER_NAMESPACE, get_logger, setup_logging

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
    "LOGGER_NAMESPACE",
    "get_logger",
    "setup_logging",
]
