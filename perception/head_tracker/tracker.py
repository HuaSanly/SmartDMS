"""组合人脸检测、头部位姿和 ROI，输出管线的头部状态。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from camera import CameraIntrinsics, get_frame_intrinsics

from .detector import FaceLandmarkerDetector
from .pose import PoseEstimate, PoseSmoother, estimate_pose
from .roi import compute_roi_bboxes, empty_roi_bboxes

__all__ = ["HeadTracker"]


class HeadTracker:
    """从单帧 BGR 图像提取驾驶员头部信息。"""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        intrinsics: CameraIntrinsics | None = None,
        detector: Any | None = None,
    ) -> None:
        cfg = config if config is not None else {}
        self.intrinsics = intrinsics
        self.pose_mode: str = cfg.get("pose_mode", "pnp_rigid")
        estimate_pose(self.pose_mode)  # 在初始化时校验配置中的策略名。
        self._previous_vectors: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
        smooth_pnp = self.pose_mode == "pnp_rigid" and cfg.get("pose_smooth", True)
        self._smoother = PoseSmoother() if smooth_pnp else None
        self._detector = FaceLandmarkerDetector(cfg) if detector is None else detector

    def _run_pnp(
        self, frame: NDArray[np.uint8], landmarks_2d: NDArray[np.float32] | None
    ) -> PoseEstimate | None:
        pose = None
        if landmarks_2d is not None:
            height, width = frame.shape[:2]
            intrinsics = get_frame_intrinsics(width, height, self.intrinsics)
            prev_rvec, prev_tvec = self._previous_vectors or (None, None)
            pose = estimate_pose(
                self.pose_mode,
                landmarks_2d=landmarks_2d,
                camera_matrix=intrinsics.camera_matrix,
                dist_coeffs=intrinsics.dist_coeffs,
                prev_rvec=prev_rvec,
                prev_tvec=prev_tvec,
            )
        if pose is None:
            self._previous_vectors = None
            if self._smoother is not None:
                self._smoother.reset()
            return None

        # 保存未平滑的解作为下一帧初值，避免把滤波滞后带入求解。
        self._previous_vectors = (pose.rvec.copy(), pose.tvec.copy())
        return self._smoother.update(pose) if self._smoother is not None else pose

    def run(
        self, frame: NDArray[np.uint8], timestamp_ms: int | None = None
    ) -> dict[str, Any]:
        """返回固定结构的头部状态，缺失字段填充为 None。"""
        if self._detector is None:
            raise RuntimeError("头部追踪器已关闭")
        raw = self._detector.detect(frame, timestamp_ms=timestamp_ms)
        landmarks_2d = raw.landmarks_2d if raw.detected else None
        if landmarks_2d is None:
            face_bbox = None
            roi_bboxes = empty_roi_bboxes()
        else:
            height, width = frame.shape[:2]
            face_bbox, roi_bboxes = compute_roi_bboxes(width, height, landmarks_2d)

        if self.pose_mode == "pnp_rigid":
            pose = self._run_pnp(frame, landmarks_2d)
        else:
            pose = estimate_pose(
                self.pose_mode,
                mp_transform_matrix=raw.mp_transform_matrix if raw.detected else None,
            )
        return {
            "detected": raw.detected,
            "face_bbox": face_bbox,
            "rvec": pose.rvec if pose is not None else None,
            "tvec": pose.tvec if pose is not None else None,
            "euler_angles": pose.euler_angles if pose is not None else None,
            "landmarks_2d": landmarks_2d,
            "landmarks_3d": None,
            "roi_bboxes": roi_bboxes,
        }

    def close(self) -> None:
        """释放检测器资源。"""
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def __enter__(self) -> HeadTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
