"""联调阶段极简 OpenCV 实时调试视图。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from math import hypot
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from camera import CameraIntrinsics, get_frame_intrinsics

__all__ = ["DebugView"]

_AXIS_POINTS = np.array(
    [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 50.0]],
    dtype=np.float64,
)
_AXIS_COLORS = ((0, 0, 255), (0, 255, 0), (255, 0, 0))
_IRIS_CENTERS = {"left_eye": 473, "right_eye": 468}
_EYE_STATE_LABELS = {False: "open", True: "closed", None: "--"}


class DebugView:
    """OpenCV 调试预览窗口，叠加管线状态、头部追踪与视线方向。"""

    def __init__(
        self, window_name: str = "Smart-DMS Debug", intrinsics: CameraIntrinsics | None = None
    ) -> None:
        self.window_name = window_name
        self.intrinsics = intrinsics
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

    def _draw_axes(
        self,
        canvas: NDArray[np.uint8],
        rvec: NDArray[np.float64],
        tvec: NDArray[np.float64],
    ) -> None:
        height, width = canvas.shape[:2]
        intrinsics = get_frame_intrinsics(width, height, self.intrinsics)
        projected, _ = cv2.projectPoints(
            _AXIS_POINTS, rvec, tvec, intrinsics.camera_matrix, intrinsics.dist_coeffs
        )
        pixels = np.rint(projected.reshape(-1, 2))
        if not np.isfinite(pixels).all() or np.abs(pixels).max() > np.iinfo(np.int32).max:
            return
        origin, *tips = (tuple(map(int, point)) for point in pixels)
        for tip, color in zip(tips, _AXIS_COLORS):
            cv2.line(canvas, origin, tip, color, 2, cv2.LINE_AA)

    def _draw_head(self, canvas: NDArray[np.uint8], head: Mapping[str, Any]) -> list[str]:
        face_bbox = head.get("face_bbox")
        roi_bboxes = head.get("roi_bboxes") or {}
        for box in (face_bbox, *roi_bboxes.values()):
            if box is not None:
                x1, y1, x2, y2 = box
                cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (0, 220, 255), 1)

        landmarks = head.get("landmarks_2d")
        if landmarks is not None:
            height, width = canvas.shape[:2]
            for x, y in landmarks[::8]:
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(canvas, (int(x), int(y)), 1, (230, 230, 230), -1)

        rvec, tvec = head.get("rvec"), head.get("tvec")
        if rvec is not None and tvec is not None:
            self._draw_axes(canvas, rvec, tvec)

        lines = []
        angles = head.get("euler_angles")
        if angles is not None:
            lines.append(
                f"Pitch: {angles['pitch']:.1f}  Yaw: {angles['yaw']:.1f}  "
                f"Roll: {angles['roll']:.1f} deg"
            )
        if tvec is not None:
            x, y, z = tvec.ravel()
            lines.append(f"Tvec (mm): {x:.1f}, {y:.1f}, {z:.1f}")
        return lines

    def _draw_gaze(
        self, canvas: NDArray[np.uint8], head: Mapping[str, Any], eye_gaze: Mapping[str, Any]
    ) -> None:
        vector, face_bbox = eye_gaze.get("gaze_vector_3d"), head.get("face_bbox")
        if vector is None or face_bbox is None:
            return

        width = face_bbox[2] - face_bbox[0]
        dx, dy = width * vector[0], width * vector[1]
        steps = min(5, int(hypot(dx, dy) / 9))
        landmarks = head.get("landmarks_2d")
        roi_bboxes = head.get("roi_bboxes") or {}

        for eye, iris in _IRIS_CENTERS.items():
            if landmarks is not None and len(landmarks) > iris and np.isfinite(landmarks[iris]).all():
                x, y = map(float, landmarks[iris])
            else:
                box = roi_bboxes.get(eye)
                if box is None:
                    continue
                x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

            origin_x, origin_y = round(x), round(y)
            for index in range(steps + 1):
                fraction = index / max(steps, 1)
                point = origin_x + round(dx * fraction), origin_y + round(dy * fraction)
                radius = round(2 + 2 * fraction)
                brightness = round(160 + 95 * fraction)
                cv2.circle(canvas, point, radius, (brightness, brightness, 0), -1, cv2.LINE_AA)

    @staticmethod
    def _eye_lines(eye_gaze: Mapping[str, Any]) -> list[str]:
        values = (
            ("EAR L", eye_gaze.get("ear_left")),
            ("EAR R", eye_gaze.get("ear_right")),
            ("MAR", eye_gaze.get("mar")),
        )
        geometry = [f"{label}: {value:.2f}" for label, value in values if value is not None]
        lines = [" | ".join(geometry)] if geometry else []
        left, right = (eye_gaze.get(f"{side}_eye_closed") for side in ("left", "right"))
        if left is not None or right is not None:
            lines.append(f"Eyes: L {_EYE_STATE_LABELS[left]} | R {_EYE_STATE_LABELS[right]}")

        temporal = []
        blink_rate = eye_gaze.get("blink_rate")
        perclos = eye_gaze.get("perclos")
        if blink_rate is not None:
            temporal.append(f"Blinks/min: {blink_rate:.1f}")
        if perclos is not None:
            temporal.append(f"PERCLOS: {perclos:.1%}")
        if temporal:
            lines.append(" | ".join(temporal))
        return lines

    def draw_overlay(
        self,
        frame: NDArray[np.uint8],
        state: Mapping[str, Any] | None = None,
    ) -> NDArray[np.uint8]:
        """在帧副本上绘制调试信息，无需打开窗口。"""
        canvas = frame.copy()
        head = state.get("head") if state is not None else None
        detail_lines = self._draw_head(canvas, head) if isinstance(head, Mapping) else []
        eye_gaze = state.get("eye_gaze") if state is not None else None
        if isinstance(eye_gaze, Mapping):
            if isinstance(head, Mapping):
                self._draw_gaze(canvas, head, eye_gaze)
            detail_lines.extend(self._eye_lines(eye_gaze))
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
        for index, line in enumerate(detail_lines):
            cv2.putText(
                canvas, line, (12, 82 + index * 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (220, 220, 220), 1, cv2.LINE_AA,
            )
        return canvas

    def render(
        self,
        frame: NDArray[np.uint8],
        state: Mapping[str, Any] | None = None,
    ) -> bool:
        """渲染一帧并处理按键退出；返回 False 表示用户请求关闭窗口。"""
        canvas = self.draw_overlay(frame, state)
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
