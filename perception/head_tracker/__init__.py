"""模块 1，负责头部世界坐标系、6D 位姿、面部关键点与标准二维 ROI。"""

from __future__ import annotations

from .detector import FaceLandmarkerDetector, FaceLandmarkerRawResult
from .pose import (
    RIGID_LANDMARK_INDICES,
    RIGID_OBJECT_POINTS,
    PoseEstimate,
    PoseSmoother,
    estimate_pose,
    mp_matrix_to_opencv_pose,
    rotation_matrix_to_euler,
    solve_pnp_rigid_pose,
)
from .roi import BBox, compute_roi_bboxes, empty_roi_bboxes
from .tracker import HeadTracker

__all__ = [
    "BBox",
    "FaceLandmarkerDetector",
    "FaceLandmarkerRawResult",
    "HeadTracker",
    "PoseEstimate",
    "PoseSmoother",
    "RIGID_LANDMARK_INDICES",
    "RIGID_OBJECT_POINTS",
    "compute_roi_bboxes",
    "empty_roi_bboxes",
    "estimate_pose",
    "mp_matrix_to_opencv_pose",
    "rotation_matrix_to_euler",
    "solve_pnp_rigid_pose",
]
