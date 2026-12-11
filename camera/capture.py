"""视频采集模块：统一支持实时摄像头（多线程最新帧）与本地视频文件（顺序逐帧）。"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from utils import get_logger, resolve_path

from .undistort import CameraIntrinsics, Undistorter, load_camera_intrinsics

__all__ = ["CameraCapture"]

logger = get_logger(__name__)

_MAX_CONSECUTIVE_FAILURES = 30


def _open_capture(source: int | str) -> cv2.VideoCapture:
    """打开摄像头或视频文件；Windows 下摄像头优先尝试 CAP_DSHOW。"""
    if isinstance(source, int):
        if sys.platform == "win32":
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
            logger.debug("CAP_DSHOW 打开摄像头 %d 失败，回退默认后端", source)
        return cv2.VideoCapture(source)

    video_path: Path = resolve_path(source)
    if not video_path.is_file():
        raise FileNotFoundError(f"找不到视频文件：{video_path}")
    return cv2.VideoCapture(str(video_path))


class CameraCapture:
    """Smart-DMS 视频采集器。

    - ``source`` 为整数时作为实时摄像头：后台守护线程持续读取，单槽位覆写保留最新帧，
      防止下游推理较慢时画面延迟累积。
    - ``source`` 为字符串时作为本地视频文件：主线程顺序逐帧读取，不丢帧，
      支持通过 ``video_loop`` 控制循环播放。
    """

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        source: int | str | None = None,
    ) -> None:
        cfg = dict(config) if config is not None else {}

        raw_source = cfg.get("source", 0) if source is None else source
        if isinstance(raw_source, bool) or not isinstance(raw_source, (int, str)):
            raise ValueError(f"camera.source 必须是整数或视频路径字符串，收到：{raw_source!r}")

        self.source: int | str = raw_source
        self.is_live_camera: bool = isinstance(raw_source, int)
        self.req_width: int = int(cfg.get("width", 1280))
        self.req_height: int = int(cfg.get("height", 720))
        self.req_fps: float = float(cfg.get("fps", 30))
        self.video_loop: bool = bool(cfg.get("video_loop", False))
        self.flip: bool = bool(cfg.get("flip", False))
        self.undistort_enabled: bool = bool(cfg.get("undistort", False))
        self.undistort_alpha: float = float(cfg.get("undistort_alpha", 0.0))
        self.intrinsics_path: str | Path | None = cfg.get("intrinsics_path")

        self._cap: cv2.VideoCapture | None = None
        self._undistorter: Undistorter | None = None
        self._intrinsics: CameraIntrinsics | None = None
        self._frame_id: int = 0
        self._width: int = 0
        self._height: int = 0
        self._fps: float = 0.0
        self._video_start_time: float = 0.0
        self._video_frame_index: int = 0

        # 实时摄像头后台线程与单槽位最新帧同步原语
        self._stop_event = threading.Event()
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._latest: tuple[int, float, NDArray[np.uint8]] | None = None
        self._ended: bool = False

    @property
    def width(self) -> int:
        """实际采集画面宽度（像素）。"""
        return self._width

    @property
    def height(self) -> int:
        """实际采集画面高度（像素）。"""
        return self._height

    @property
    def fps(self) -> float:
        """实际采集帧率。"""
        return self._fps

    @property
    def intrinsics(self) -> CameraIntrinsics | None:
        """启动后的有效内参，采用水平镜像前的像素坐标。"""
        return self._intrinsics

    @property
    def is_running(self) -> bool:
        """采集器当前是否处于打开运行状态。"""
        return self._cap is not None and self._cap.isOpened() and not self._ended

    def start(self) -> CameraCapture:
        """打开采集源；实时摄像头同时启动后台采集线程。"""
        if self._cap is not None and self._cap.isOpened():
            return self

        cap = _open_capture(self.source)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"无法打开视频源：{self.source!r}")

        try:
            if self.is_live_camera:
                if self.req_width > 0:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
                if self.req_height > 0:
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
                if self.req_fps > 0:
                    cap.set(cv2.CAP_PROP_FPS, self.req_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            raw_intrinsics = load_camera_intrinsics(width, height, path=self.intrinsics_path)
            undistorter = None
            if self.undistort_enabled:
                undistorter = Undistorter(raw_intrinsics, alpha=self.undistort_alpha)
        except Exception:
            cap.release()
            raise

        self._cap = cap
        self._undistorter = undistorter
        self._intrinsics = undistorter.effective_intrinsics if undistorter else raw_intrinsics
        self._width, self._height, self._fps = width, height, fps
        self._frame_id = 0
        self._video_start_time = time.time()
        self._video_frame_index = 0
        self._latest = None
        self._ended = False
        self._stop_event.clear()

        mode = "实时摄像头（多线程最新帧）" if self.is_live_camera else "本地视频（顺序逐帧）"
        logger.info(
            "视频源已打开 | mode=%s | source=%r | size=%dx%d | fps=%.1f | flip=%s | undistort=%s",
            mode,
            self.source,
            self._width,
            self._height,
            self._fps,
            self.flip,
            undistorter is not None and undistorter.enabled,
        )

        if self.is_live_camera:
            self._thread = threading.Thread(
                target=self._camera_loop,
                name=f"smart-dms-camera-{self.source}",
                daemon=True,
            )
            self._thread.start()

        return self

    def _preprocess_frame(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        if self._undistorter is not None:
            frame = self._undistorter.apply(frame)
        if self.flip:
            frame = cv2.flip(frame, 1)
        return frame

    def _camera_loop(self) -> None:
        """实时摄像头后台采集循环：持续覆盖最新帧，不积压旧帧。"""
        failures = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                if failures >= _MAX_CONSECUTIVE_FAILURES:
                    logger.error("摄像头连续 %d 次读取失败，停止采集", failures)
                    break
                time.sleep(0.005)
                continue

            failures = 0
            frame = self._preprocess_frame(frame)

            ts = time.time()
            with self._condition:
                self._frame_id += 1
                self._latest = (self._frame_id, ts, frame)
                self._condition.notify_all()

        with self._condition:
            self._ended = True
            self._condition.notify_all()

    def _read_video_frame(self) -> tuple[int, float, NDArray[np.uint8]] | None:
        """本地视频文件顺序逐帧读取（不丢帧）。"""
        if self._cap is None or self._ended:
            return None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            if self.video_loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                self._video_frame_index = 0
            if not ok or frame is None:
                self._ended = True
                return None

        frame = self._preprocess_frame(frame)
        self._frame_id += 1
        # 用视频时间轴计算间隔，避免离线推理速度改变眨眼和闭眼时长。
        position_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
        if isfinite(position_ms) and (position_ms > 0 or self._video_frame_index == 0):
            timestamp = self._video_start_time + max(position_ms, 0.0) / 1000.0
        elif isfinite(self._fps) and self._fps > 0:
            timestamp = self._video_start_time + self._video_frame_index / self._fps
        else:
            timestamp = time.time()
        self._video_frame_index += 1
        return (self._frame_id, timestamp, frame)

    def read(
        self, timeout: float = 3.0
    ) -> tuple[int, float, NDArray[np.uint8]] | None:
        """获取下一帧 ``(frame_id, timestamp, frame)``；流结束或超时返回 ``None``。"""
        if self._cap is None:
            raise RuntimeError("请先调用 start() 或使用 with CameraCapture(...) 上下文")

        if not self.is_live_camera:
            return self._read_video_frame()

        deadline = time.monotonic() + timeout
        with self._condition:
            while (
                self._latest is None
                and not self._ended
                and not self._stop_event.is_set()
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning("等待摄像头新帧超时（%.1fs）", timeout)
                    return None
                self._condition.wait(timeout=remaining)

            if self._latest is None:
                return None

            packet = self._latest
            self._latest = None
            return packet

    def stop(self) -> None:
        """停止采集线程并释放视频源句柄。"""
        self._stop_event.set()
        with self._condition:
            self._ended = True
            self._latest = None
            self._condition.notify_all()

        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("视频源已释放（source=%r）", self.source)

    def __enter__(self) -> CameraCapture:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
