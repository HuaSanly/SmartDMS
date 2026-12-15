"""组合人脸检测、头部位姿和 ROI，输出管线的头部状态。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from camera import CameraIntrinsics, get_frame_intrinsics
from utils.bbox import FloatBox, smooth_box

from .detector import FaceLandmarkerDetector
from .pose import PoseEstimate, PoseSmoother, estimate_pose
from .roi import BBox, _clip_box, compute_roi_bboxes, empty_roi_bboxes

__all__ = ["HeadTracker"]


def _face_jumped(previous: BBox, current: BBox) -> bool:
    x1, y1, x2, y2 = previous
    left, top, right, bottom = current
    overlaps = max(x1, left) < min(x2, right) and max(y1, top) < min(y2, bottom)
    shift = math.hypot(x1 + x2 - left - right, y1 + y2 - top - bottom) / 2
    return not overlaps and shift > 1.2 * (x2 - x1)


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
        self._previous_face_bbox: BBox | None = None
        smooth_pnp = self.pose_mode == "pnp_rigid" and cfg.get("pose_smooth", True)
        self._smoother = PoseSmoother() if smooth_pnp else None
        self._bbox_smooth = cfg.get("bbox_smooth", True)
        self._bbox_history: dict[str, FloatBox] = {}
        self._bbox_frame_size: tuple[int, int] | None = None
        self._detector = FaceLandmarkerDetector(cfg) if detector is None else detector

    def _reset_pose(self) -> None:
        self._previous_vectors = None
        if self._smoother is not None:
            self._smoother.reset()

    def _smooth_bbox(self, name: str, box: BBox | None, width: int, height: int) -> BBox | None:
        if box is None:
            self._bbox_history.pop(name, None)
            return None
        previous = self._bbox_history.get(name)
        if previous is not None:
            filtered = smooth_box(previous, box, dead_zone=1.75)
            rounded = _clip_box(tuple(map(round, filtered)), width, height)
            if rounded is not None:
                self._bbox_history[name] = filtered
                return rounded
        self._bbox_history[name] = box
        return box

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
            self._reset_pose()
            return None

        # 保存未平滑的解作为下一帧初值，避免把滤波滞后带入求解。
        self._previous_vectors = (pose.rvec.copy(), pose.tvec.copy())
        return self._smoother.update(pose) if self._smoother is not None else pose

    def run(
        self, frame: NDArray[np.uint8], timestamp_ms: int | None = None
    ) -> dict[str, Any]:
        """返回主驾头部状态与旁人脸框，缺失字段填充为 None 或空列表。"""
        if self._detector is None:
            raise RuntimeError("头部追踪器已关闭")
        raw = self._detector.detect(frame, timestamp_ms=timestamp_ms)
        height, width = frame.shape[:2]
        landmarks_2d = raw.landmarks_2d if raw.detected else None
        if landmarks_2d is None:
            face_bbox = None
            roi_bboxes = empty_roi_bboxes()
        else:
            face_bbox, roi_bboxes = compute_roi_bboxes(width, height, landmarks_2d)

        previous_bbox = self._previous_face_bbox
        if face_bbox is not None and previous_bbox is not None and _face_jumped(previous_bbox, face_bbox):
            self._reset_pose()
            self._bbox_history.clear()
        self._previous_face_bbox = face_bbox

        if face_bbox is None or self._bbox_frame_size != (height, width):
            self._bbox_history.clear()
        self._bbox_frame_size = (height, width)
        if self._bbox_smooth and face_bbox is not None:
            face_bbox = self._smooth_bbox("face", face_bbox, width, height)
            roi_bboxes = {
                name: self._smooth_bbox(name, box, width, height) for name, box in roi_bboxes.items()
            }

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
            "other_face_bboxes": list(getattr(raw, "other_face_bboxes", ())),
        }

    def reset(self) -> None:
        """清除位姿和二维框历史与人脸锚点。"""
        self._reset_pose()
        self._bbox_history.clear()
        self._previous_face_bbox = None
        reset_detector = getattr(self._detector, "reset", None)
        if callable(reset_detector):
            reset_detector()

    def close(self) -> None:
        """释放检测器资源。"""
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def __enter__(self) -> HeadTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
