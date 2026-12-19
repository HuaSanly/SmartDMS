"""联调阶段极简 OpenCV 实时调试视图。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from math import hypot
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from camera import CameraIntrinsics, get_frame_intrinsics
from perception.behavior_tracker.inference.geometry import center, iou, parse_box
from utils.bbox import FloatBox, smooth_box

__all__ = ["DebugView", "OverlayOptions"]

_AXIS_POINTS = np.array(
    [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 50.0]],
    dtype=np.float64,
)
_AXIS_COLORS = ((0, 0, 255), (0, 255, 0), (255, 0, 0))
_IRIS_CENTERS = {"left_eye": 473, "right_eye": 468}
_EYE_STATE_LABELS = {False: "open", True: "closed", None: "--"}
_DisplayBox = tuple[int, int, int, int]
_TextLine = tuple[str, tuple[int, int, int]]


@dataclass(frozen=True)
class OverlayOptions:
    """仅控制可视化。默认与主程序的完整叠加一致。"""

    face: bool = True
    other_faces: bool = True
    left_eye_roi: bool = True
    right_eye_roi: bool = True
    upper_body: bool = True
    mouth_roi: bool = True
    landmarks: bool = True
    axes: bool = True
    gaze_vectors: bool = True
    alignment: bool = True
    objects: bool = True
    hands: bool = True
    behaviors: bool = True
    runtime: bool = True
    angles: bool = True
    translation: bool = True
    eye_geometry: bool = True
    eye_states: bool = True
    temporal: bool = True
    gaze_angles: bool = True
    gaze_status: bool = True
    eye_in_head: bool = True
    driver: bool = True
    events: bool = True


class DebugView:
    """OpenCV 调试预览窗口，叠加帧率、管线状态与多模态感知结果。"""

    def __init__(
        self, window_name: str = "Smart-DMS Debug", intrinsics: CameraIntrinsics | None = None
    ) -> None:
        self.window_name = window_name
        self.intrinsics = intrinsics
        self._last_ts: float | None = None
        self._fps: float = 0.0
        self._opened: bool = False
        self._show_detections = True
        self._box_frame_size: tuple[int, int] | None = None
        self._display_boxes: dict[str, list[tuple[str, FloatBox]]] = {}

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

    def _draw_head(
        self, canvas: NDArray[np.uint8], head: Mapping[str, Any], options: OverlayOptions,
    ) -> list[str]:
        if self._show_detections and options.other_faces:
            color = (140, 140, 140)
            for x1, y1, x2, y2 in head.get("other_face_bboxes") or ():
                cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), color, 1)
                cv2.putText(canvas, "other", (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, color, 1, cv2.LINE_AA)

        boxes = [head.get("face_bbox")] if options.face else []
        roi_flags = {"left_eye": options.left_eye_roi, "right_eye": options.right_eye_roi,
                     "mouth": options.mouth_roi, "upper_body": options.upper_body}
        boxes.extend(roi for name, roi in (head.get("roi_bboxes") or {}).items()
                     if roi_flags.get(name, True))
        for box in boxes:
            if box is not None:
                x1, y1, x2, y2 = box
                cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (0, 220, 255), 1)

        landmarks = head.get("landmarks_2d")
        if options.landmarks and landmarks is not None:
            height, width = canvas.shape[:2]
            for x, y in landmarks[::8]:
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(canvas, (int(x), int(y)), 1, (230, 230, 230), -1)

        rvec, tvec = head.get("rvec"), head.get("tvec")
        if options.axes and rvec is not None and tvec is not None:
            self._draw_axes(canvas, rvec, tvec)

        lines = []
        angles = head.get("euler_angles")
        if options.angles and isinstance(angles, Mapping):
            values = [f"{axis.capitalize()}: {angles[axis]:+.1f}" for axis in ("pitch", "yaw", "roll")
                      if angles.get(axis) is not None]
            if values:
                lines.append("Head: " + " | ".join(values) + " deg")
        if options.translation and tvec is not None:
            x, y, z = tvec.ravel()
            lines.append(f"Tvec (mm): {x:.1f}, {y:.1f}, {z:.1f}")
        return lines

    def _smooth_display_boxes(
        self, group: str, boxes: list[tuple[str, _DisplayBox]], *, minimum_iou: float = 0.25
    ) -> list[_DisplayBox]:
        previous = self._display_boxes.get(group, [])
        current: list[tuple[str, FloatBox]] = []
        used = set()
        display = []
        for label, box in boxes:
            x1, y1, x2, y2 = box
            if x1 >= x2 or y1 >= y2:
                display.append(box)
                continue
            score, match = max(
                ((iou(old_box, box), index) for index, (old_label, old_box) in enumerate(previous)
                 if index not in used and old_label == label),
                default=(-1.0, -1),
            )
            filtered: FloatBox = (x1, y1, x2, y2)
            if score >= minimum_iou:
                used.add(match)
                filtered = smooth_box(previous[match][1], filtered)
            current.append((label, filtered))
            left, top, right, bottom = map(round, filtered)
            display.append((left, top, right, bottom) if left < right and top < bottom else box)
        self._display_boxes[group] = current
        return display

    def _draw_behaviors(
        self,
        canvas: NDArray[np.uint8],
        behaviors: list[Mapping[str, Any]],
        observation: Mapping[str, Any] | None,
        options: OverlayOptions,
    ) -> list[_TextLine]:
        height, width = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        def draw_box(
            box: tuple[int, int, int, int], label: str, color: tuple[int, int, int],
            thickness: int, font_scale: float,
        ) -> None:
            x1, y1, x2, y2 = box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                return
            cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), color, thickness)
            (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, 1)
            text_x = max(0, min(x1, width - text_width - 1))
            text_y = y1 - 4 if y1 >= text_height + 4 else y1 + text_height + 3
            text_y = max(0, min(text_y, height - baseline - 1))
            cv2.putText(canvas, label, (text_x, text_y), font, font_scale, color, 1, cv2.LINE_AA)

        observation = observation or {}
        available = bool(observation) and observation.get("state") != "unavailable"
        smooth = available and observation.get("state") not in ("awaiting_frame", "inference_error")
        if self._box_frame_size != (height, width) or not smooth:
            self._display_boxes.clear()
        self._box_frame_size = (height, width)

        objects = (observation.get("objects") or []) if available else []
        hands = (observation.get("hand_bboxes") or []) if available else []
        object_boxes = [(item["label"], item["bbox"]) for item in objects]
        hand_boxes = [("hand", box) for box in hands]
        behavior_boxes = [(item["label"], item["bbox"]) for item in behaviors]
        if smooth:
            object_display = self._smooth_display_boxes("objects", object_boxes)
            hand_display = self._smooth_display_boxes("hands", hand_boxes)
            behavior_display = self._smooth_display_boxes("behaviors", behavior_boxes, minimum_iou=0.0)
        else:
            object_display = [box for _, box in object_boxes]
            hand_display = hands
            behavior_display = [box for _, box in behavior_boxes]

        if self._show_detections and options.objects:
            for item, box in zip(objects, object_display):
                draw_box(box, f"{item['label']} {item['conf']:.2f}", (0, 165, 255), 1, 0.5)
        if self._show_detections and options.hands:
            for box in hand_display:
                draw_box(box, "hand", (100, 255, 140), 1, 0.5)

        red = (0, 0, 255)
        if options.behaviors:
            for item, box in zip(behaviors, behavior_display):
                label = f"{item['label'].upper()} {item['conf']:.2f} ({item['duration_sec']:.1f}s)"
                draw_box(box, label, red, 2, 0.55)

        if not available:
            return []
        driver_lock = observation.get("driver_lock", "searching").upper()
        driver_id = observation.get("driver_id")
        driver = driver_lock if driver_id is None else f"{driver_lock} (id={driver_id})"
        lock_colors = {"LOCKED": (0, 255, 0), "LOST": (0, 140, 255)}
        lock_color = lock_colors.get(driver_lock, (0, 220, 255))
        events = ", ".join(f"{item['label']} ({item['duration_sec']:.1f}s)" for item in behaviors)
        lines = []
        if options.driver:
            lines.append((f"Driver: {driver} | Objects: {len(objects)} | Hands: {len(hands)}", lock_color))
        if options.events:
            lines.append((f"Behavior: {events or 'NONE'}", red if events else (220, 220, 220)))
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
    def _draw_gaze_alignment(
        canvas: NDArray[np.uint8], eye_gaze: Mapping[str, Any], observation: Mapping[str, Any],
    ) -> None:
        origin = eye_gaze.get("gaze_origin_2d")
        if origin is None or not np.isfinite(origin).all():
            return
        start = np.asarray(origin)
        color = (30, 255, 170)
        for item in observation.get("gaze_alignment") or ():
            if not item.get("aligned") or (box := parse_box(item.get("bbox"))) is None:
                continue
            target = center(box)
            delta = target - start
            length = np.linalg.norm(delta)
            for offset in range(0, int(length), 14):
                a, b = (start + delta * fraction for fraction in (offset / length, min(1, (offset + 8) / length)))
                cv2.line(canvas, tuple(map(round, a)), tuple(map(round, b)), color, 2, cv2.LINE_AA)
            cv2.circle(canvas, tuple(map(round, target)), 6, color, 2, cv2.LINE_AA)

    @staticmethod
    def _eye_lines(eye_gaze: Mapping[str, Any], options: OverlayOptions) -> list[str]:
        values = (
            ("EAR L", eye_gaze.get("ear_left")),
            ("EAR R", eye_gaze.get("ear_right")),
            ("MAR", eye_gaze.get("mar")),
        )
        geometry = [f"{label}: {value:.2f}" for label, value in values if value is not None]
        lines = [" | ".join(geometry)] if options.eye_geometry and geometry else []
        left, right = (eye_gaze.get(f"{side}_eye_closed") for side in ("left", "right"))
        if options.eye_states and (left is not None or right is not None):
            lines.append(f"Eyes: L {_EYE_STATE_LABELS[left]} | R {_EYE_STATE_LABELS[right]}")

        temporal = []
        blink_rate = eye_gaze.get("blink_rate")
        perclos = eye_gaze.get("perclos")
        if blink_rate is not None:
            temporal.append(f"Blinks/min: {blink_rate:.1f}")
        if perclos is not None:
            temporal.append(f"PERCLOS: {perclos:.1%}")
        if options.temporal and temporal:
            lines.append(" | ".join(temporal))
        pitch_down = eye_gaze.get("gaze_pitch_down_deg")
        if pitch_down is None and eye_gaze.get("gaze_pitch_deg") is not None:
            pitch_down = -eye_gaze["gaze_pitch_deg"]
        gaze_values = (("PitchDown", pitch_down), ("Yaw", eye_gaze.get("gaze_yaw_deg")))
        gaze_line = [f"{label} {value:+.1f} deg" for label, value in gaze_values if value is not None]
        if not options.gaze_angles:
            gaze_line.clear()
        if options.gaze_status and "gaze_valid" in eye_gaze:
            confidence = eye_gaze.get("gaze_confidence")
            score = "--" if confidence is None else f"{confidence:.2f}"
            status = "Valid" if eye_gaze["gaze_valid"] else (eye_gaze.get("gaze_invalid_reason") or "Invalid")
            gaze_line.extend((f"Zone {eye_gaze.get('gaze_target', 'unknown')}", f"Conf {score} | {status}"))
        if gaze_line:
            lines.append("Gaze: " + " | ".join(gaze_line))
        offsets = [f"{axis.capitalize()} {angle:+.1f} deg" for axis in ("yaw", "pitch")
                   if (angle := eye_gaze.get(f"eye_in_head_{axis}_deg")) is not None]
        if options.eye_in_head and offsets:
            lines.append("Eye-in-Head: " + " | ".join(offsets))
        return lines

    def draw_layers(
        self,
        frame: NDArray[np.uint8],
        state: Mapping[str, Any] | None = None,
        *,
        options: OverlayOptions = OverlayOptions(),
        fps: float | None = None,
    ) -> tuple[NDArray[np.uint8], list[_TextLine]]:
        """共享几何叠加和文本数据，由各窗口按自身分辨率排版。"""
        canvas = frame.copy()
        head = state.get("head") if state is not None else None
        detail_lines = self._draw_head(canvas, head, options) if isinstance(head, Mapping) else []
        eye_gaze = state.get("eye_gaze") if state is not None else None
        if isinstance(eye_gaze, Mapping):
            if options.gaze_vectors and isinstance(head, Mapping):
                self._draw_gaze(canvas, head, eye_gaze)
            detail_lines.extend(self._eye_lines(eye_gaze, options))
        behaviors = (state.get("behaviors") or []) if state is not None else []
        observation = state.get("behavior_observation") if state is not None else None
        behavior_lines = self._draw_behaviors(canvas, behaviors, observation, options)
        if options.alignment and isinstance(eye_gaze, Mapping) and isinstance(observation, Mapping):
            self._draw_gaze_alignment(canvas, eye_gaze, observation)
        lines = [(line, (220, 220, 220)) for line in detail_lines] + behavior_lines
        if options.runtime:
            phase = state.get("phase", "-") if state is not None else "-"
            latency = state.get("latency_ms", {}) if state is not None else {}
            total_ms = latency.get("total", 0.0) if isinstance(latency, Mapping) else 0.0
            rate = self._update_fps() if fps is None else fps
            info = f"FPS: {rate:5.1f} | Phase: {phase} | Pipeline: {total_ms:.2f} ms"
            lines.insert(0, (info, (0, 255, 0)))
        return canvas, lines

    def draw_overlay(
        self, frame: NDArray[np.uint8], state: Mapping[str, Any] | None = None,
    ) -> NDArray[np.uint8]:
        """在帧副本上绘制调试信息，无需打开窗口。"""
        canvas, lines = self.draw_layers(frame, state)
        info_line, _ = lines.pop(0)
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
        for index, (line, color) in enumerate(lines):
            cv2.putText(
                canvas, line, (12, 82 + index * 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 1, cv2.LINE_AA,
            )
        return canvas

    def render(
        self,
        frame: NDArray[np.uint8],
        state: Mapping[str, Any] | None = None,
    ) -> bool:
        """渲染一帧并处理显示切换与退出；返回 False 表示关闭窗口。"""
        canvas = self.draw_overlay(frame, state)
        cv2.imshow(self.window_name, canvas)
        self._opened = True

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key in (ord("h"), ord("H")):
            self._show_detections = not self._show_detections

        # 用户点击窗口右上角关闭按钮时同步退出
        try:
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            return False

        return True

    def close(self) -> None:
        """安全关闭调试窗口。"""
        self._display_boxes.clear()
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
