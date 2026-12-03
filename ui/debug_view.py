"""联调阶段极简 OpenCV 实时调试视图。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

__all__ = ["DebugView"]


class DebugView:
    """OpenCV 调试预览窗口，叠加基础帧率与管线状态。"""

    def __init__(self, window_name: str = "Smart-DMS Debug") -> None:
        self.window_name = window_name
        self._last_ts: float | None = None
        self._fps: float = 0.0
        self._opened: bool = False

    def _update_fps(self) -> float:
        now = time.perf_counter()
        if self._last_ts is not None:
            dt = now - self._last_ts
            if dt > 0:
                inst_fps = 1.0 / dt
                self._fps = inst_fps if self._fps == 0.0 else 0.9 * self._fps + 0.1 * inst_fps
        self._last_ts = now
        return self._fps

    def render(
        self,
        frame: NDArray[np.uint8],
        state: Mapping[str, Any] | None = None,
    ) -> bool:
        """渲染一帧并处理按键退出；返回 False 表示用户请求关闭窗口。"""
        canvas = frame.copy()
        fps = self._update_fps()

        phase = state.get("phase", "-") if state is not None else "-"
        latency = state.get("latency_ms", {}) if state is not None else {}
        total_ms = latency.get("total", 0.0) if isinstance(latency, Mapping) else 0.0

        info_line = f"FPS: {fps:5.1f} | Phase: {phase} | Pipeline: {total_ms:.2f} ms"
        cv2.putText(
            canvas,
            info_line,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Press Q or ESC to quit",
            (12, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(self.window_name, canvas)
        self._opened = True

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return False

        # 用户点击窗口右上角关闭按钮时同步退出
        try:
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            return False

        return True

    def close(self) -> None:
        """安全关闭调试窗口。"""
        if not self._opened:
            return
        try:
            cv2.destroyWindow(self.window_name)
        except cv2.error:
            pass
        self._opened = False

    def __enter__(self) -> DebugView:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
