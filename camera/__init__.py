"""视频采集与预处理层，提供统一的实时摄像头与本地视频采集接口。"""

from .capture import CameraCapture
from .undistort import (
    CameraIntrinsics,
    DEFAULT_INTRINSICS_PATH,
    Undistorter,
    get_frame_intrinsics,
    load_camera_intrinsics,
)

__all__ = [
    "CameraCapture",
    "CameraIntrinsics",
    "DEFAULT_INTRINSICS_PATH",
    "Undistorter",
    "get_frame_intrinsics",
    "load_camera_intrinsics",
]
