"""ONNX Runtime GPU 依赖目录注册工具。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = ["register_cuda_dll_dirs"]

_CUDA_DLL_HANDLES: list[object] = []
_REGISTERED_DIRS: set[str] = set()


def register_cuda_dll_dirs() -> None:
    """在 Windows 上注册 pip 安装的 nvidia/*/bin 目录，确保 CUDA 12 / cuDNN 9 DLL 可加载。"""
    if os.name != "nt":
        return
    candidates: list[Path] = []
    if custom := os.environ.get("SMARTDMS_CUDA_DLL_DIR"):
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
        key = resolved.lower()
        if hasattr(os, "add_dll_directory") and key not in _REGISTERED_DIRS:
            try:
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(resolved))
                _REGISTERED_DIRS.add(key)
            except OSError:
                pass
        if key not in existing:
            added.append(resolved)
            existing.add(key)
    if added:
        os.environ["PATH"] = (
            os.pathsep.join([*added, current_path]) if current_path else os.pathsep.join(added)
        )
