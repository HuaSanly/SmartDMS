"""视频采集与预处理层，提供统一的实时摄像头与本地视频采集接口。"""

from .capture import CameraCapture

__all__ = ["CameraCapture"]
