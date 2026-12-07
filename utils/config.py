"""读取 Smart-DMS 的运行参数和环境变量。"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict

import dotenv
import yaml

__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_PARAMS_PATH",
    "DEFAULT_ENV_PATH",
    "resolve_path",
    "load_yaml",
    "load_params",
    "get_module_config",
    "is_module_enabled",
    "load_env",
    "get_env",
]

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_PARAMS_PATH: Path = PROJECT_ROOT / "configs" / "params.yaml"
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


def load_env(path: str | Path | None = None, *, override: bool = False) -> bool:
    """从指定 .env 文件加载环境变量，文件不存在时返回 False。"""
    env_path = resolve_path(DEFAULT_ENV_PATH if path is None else path)
    if not env_path.is_file():
        return False
    return dotenv.load_dotenv(dotenv_path=env_path, override=override)


def get_env(key: str, default: str | None = None) -> str | None:
    """读取环境变量，保留显式设置的空字符串。"""
    return os.getenv(key, default)
