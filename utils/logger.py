"""Smart-DMS 统一日志配置。"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import RLock

__all__ = ["LOGGER_NAMESPACE", "get_logger", "setup_logging"]

LOGGER_NAMESPACE = "smart_dms"
_setup_lock = RLock()
_configured = False


def setup_logging(
    level: int | str = "INFO",
    log_file: str | Path | None = None,
    *,
    console: bool = True,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """设置日志级别及输出，并替换命名空间中已有的处理器。"""
    global _configured

    if isinstance(level, bool):
        raise ValueError(f"无效的日志级别 {level!r}")
    numeric_level: int | str = level
    if isinstance(level, str):
        numeric_level = logging.getLevelName(level.upper())
    if not isinstance(numeric_level, int) or numeric_level < 0:
        raise ValueError(f"无效的日志级别 {level!r}")

    logger = logging.getLogger(LOGGER_NAMESPACE)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    with _setup_lock:
        handlers: list[logging.Handler] = []
        if console:
            handlers.append(logging.StreamHandler(sys.stderr))
        if log_file is not None:
            log_path = Path(log_file).expanduser()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(
                RotatingFileHandler(
                    log_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
                )
            )

        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()

        logger.setLevel(numeric_level)
        logger.propagate = False
        for handler in handlers:
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        if not handlers:
            logger.addHandler(logging.NullHandler())
        _configured = True

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """获取统一命名空间下的 logger，首次使用时启用默认输出。"""
    logger = logging.getLogger(LOGGER_NAMESPACE)
    with _setup_lock:
        if not _configured and not logger.handlers:
            setup_logging()

    if not name or name == LOGGER_NAMESPACE:
        return logger
    if name.startswith(f"{LOGGER_NAMESPACE}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAMESPACE}.{name}")
