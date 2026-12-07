from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = frozenset((".jpg", ".jpeg", ".png", ".webp", ".bmp"))


def read_image(path: Path) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def write_image(path: Path, image: np.ndarray) -> None:
    success, buffer = cv2.imencode(path.suffix, image)
    if not success:
        raise OSError(f"Cannot encode image: {path}")
    path.write_bytes(buffer.tobytes())


class Frames:
    def __init__(self, source: str, camera_size: tuple[int, int] | None = None):
        self.camera = source.isdecimal()
        self.camera_size = camera_size
        self.path = Path(source)
        self.image = not self.camera and self.path.suffix.lower() in IMAGE_SUFFIXES
        self.capture = None
        self.fps = 0.0

    def __enter__(self) -> Frames:
        if not self.image:
            self.capture = cv2.VideoCapture(int(str(self.path)) if self.camera else str(self.path))
            if not self.capture.isOpened():
                self.capture.release()
                raise OSError(f"Cannot open video source: {self.path}")
            if self.camera and self.camera_size is not None:
                width, height = self.camera_size
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.fps = fps if math.isfinite(fps) and fps > 0 else 0.0
        return self

    def __iter__(self):
        if self.image:
            frame = read_image(self.path)
            if frame is None:
                raise ValueError(f"Cannot decode image: {self.path}")
            yield 0, 0.0, frame
            return
        previous = -1.0
        index = 0
        while self.capture is not None:
            success, frame = self.capture.read()
            if not success:
                if not index:
                    raise OSError(f"No frames from {self.path}")
                return
            if self.camera:
                timestamp = time.monotonic()
            else:
                timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not math.isfinite(timestamp) or timestamp <= previous:
                    if not self.fps:
                        raise ValueError(f"No usable frame timestamps or FPS: {self.path}")
                    timestamp = max(index / self.fps, previous + 1.0 / self.fps)
            yield index, timestamp, frame
            previous = timestamp
            index += 1

    def __exit__(self, *_):
        if self.capture is not None:
            self.capture.release()


def video_writer(path: Path, size: tuple[int, int], fps: float) -> cv2.VideoWriter:
    if path.suffix.lower() not in (".avi", ".mp4"):
        raise ValueError("Video output must end in .mp4 or .avi")
    fourcc = "MJPG" if path.suffix.lower() == ".avi" else "mp4v"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    if not writer.isOpened():
        writer.release()
        raise OSError(f"Cannot open video writer: {path}")
    return writer
