"""头部 6D 位姿估计策略与坐标转换。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

__all__ = [
    "RIGID_LANDMARK_INDICES",
    "RIGID_OBJECT_POINTS",
    "PoseEstimate",
    "PoseSmoother",
    "estimate_pose",
    "mp_matrix_to_opencv_pose",
    "rotation_matrix_to_euler",
    "solve_pnp_rigid_pose",
]

_AXIS_FLIP = np.diag([1.0, -1.0, -1.0])
_MIN_DEPTH_MM = 50.0
_MAX_REPROJECTION_RMSE_PX = 25.0

RIGID_LANDMARK_INDICES = (1, 2, 168, 10, 33, 133, 362, 263, 234, 454)
RIGID_OBJECT_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),        # 鼻尖（原点）
        (0.0, 14.0, 14.0),      # 鼻下点
        (0.0, -34.0, 18.0),     # 鼻根
        (0.0, -92.0, 38.0),     # 额头中心
        (-46.0, -30.0, 32.0),   # 驾驶员右眼外角
        (-16.0, -30.0, 26.0),   # 驾驶员右眼内角
        (16.0, -30.0, 26.0),    # 驾驶员左眼内角
        (46.0, -30.0, 32.0),    # 驾驶员左眼外角
        (-73.0, -10.0, 92.0),   # 驾驶员右侧颧弓
        (73.0, -10.0, 92.0),    # 驾驶员左侧颧弓
    ],
    dtype=np.float64,
)
RIGID_OBJECT_POINTS.setflags(write=False)


@dataclass(frozen=True)
class PoseEstimate:
    """OpenCV 旋转向量、毫米平移向量和以度表示的欧拉角。"""

    rvec: NDArray[np.float64]
    tvec: NDArray[np.float64]
    euler_angles: dict[str, float]


def rotation_matrix_to_euler(R: NDArray[np.float64]) -> dict[str, float]:
    """按 Rz(roll) @ Ry(yaw) @ Rx(pitch) 分解，奇异点约定 roll 为零。"""
    cos_yaw = math.hypot(R[0, 0], R[1, 0])
    yaw = math.atan2(-R[2, 0], cos_yaw)
    if cos_yaw > 1e-8:
        pitch = math.atan2(R[2, 1], R[2, 2])
        roll = math.atan2(R[1, 0], R[0, 0])
    else:
        pitch = math.atan2(-R[1, 2], R[1, 1])
        roll = 0.0
    return {"pitch": math.degrees(pitch), "yaw": math.degrees(yaw), "roll": math.degrees(roll)}


def mp_matrix_to_opencv_pose(mp_matrix: NDArray[np.float64]) -> PoseEstimate:
    """将 MediaPipe 的 OpenGL 风格变换转换为 OpenCV 坐标与毫米单位。"""
    matrix = np.asarray(mp_matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("MediaPipe 位姿矩阵必须是有限的 (4, 4) 数组")

    rotation = _AXIS_FLIP @ matrix[:3, :3] @ _AXIS_FLIP
    u, _, vh = np.linalg.svd(rotation)
    if np.linalg.det(u @ vh) < 0.0:
        u[:, -1] *= -1.0
    rotation = u @ vh
    rvec, _ = cv2.Rodrigues(rotation)
    tvec = (_AXIS_FLIP @ matrix[:3, 3:4]) * 10.0
    return PoseEstimate(rvec=rvec, tvec=tvec, euler_angles=rotation_matrix_to_euler(rotation))


def solve_pnp_rigid_pose(
    landmarks_2d: NDArray[np.float32],
    camera_matrix: NDArray[np.float64],
    dist_coeffs: NDArray[np.float64],
    prev_rvec: NDArray[np.float64] | None = None,
    prev_tvec: NDArray[np.float64] | None = None,
) -> PoseEstimate | None:
    """用鼻尖为原点的毫米参考模型估计头姿，求解失败时返回 None。"""
    if landmarks_2d.shape != (478, 2) or camera_matrix.shape != (3, 3) or dist_coeffs.size != 5:
        return None
    image_points = np.ascontiguousarray(landmarks_2d[RIGID_LANDMARK_INDICES, :], dtype=np.float64)
    if not all(np.isfinite(data).all() for data in (image_points, camera_matrix, dist_coeffs)):
        return None

    def solve(
        flags: int,
        guess: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        # OpenCV 可能原地修改初值，复制后允许安全回退。
        rvec, tvec = (vector.copy() for vector in guess) if guess is not None else (None, None)
        try:
            ok, rvec, tvec = cv2.solvePnP(
                RIGID_OBJECT_POINTS, image_points, camera_matrix, dist_coeffs,
                rvec=rvec, tvec=tvec, useExtrinsicGuess=guess is not None, flags=flags,
            )
        except cv2.error:
            return None
        if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            return None
        return (
            rvec.astype(np.float64, copy=False).reshape(3, 1),
            tvec.astype(np.float64, copy=False).reshape(3, 1),
        )

    def validate(
        candidate: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
    ) -> PoseEstimate | None:
        if candidate is None:
            return None
        rvec, tvec = candidate
        if tvec[2, 0] <= _MIN_DEPTH_MM:
            return None
        try:
            projected, _ = cv2.projectPoints(
                RIGID_OBJECT_POINTS, rvec, tvec, camera_matrix, dist_coeffs
            )
            rotation, _ = cv2.Rodrigues(rvec)
        except cv2.error:
            return None
        residuals = projected.reshape(-1, 2) - image_points
        rmse = np.sqrt(np.mean(np.sum(residuals**2, axis=1)))
        if not np.isfinite(rmse) or rmse > _MAX_REPROJECTION_RMSE_PX:
            return None
        return PoseEstimate(rvec=rvec, tvec=tvec, euler_angles=rotation_matrix_to_euler(rotation))

    if prev_rvec is not None and prev_tvec is not None and prev_rvec.size == prev_tvec.size == 3:
        rvec = np.asarray(prev_rvec, dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(prev_tvec, dtype=np.float64).reshape(3, 1)
        if tvec[2, 0] > 0 and np.isfinite(rvec).all() and np.isfinite(tvec).all():
            pose = validate(solve(cv2.SOLVEPNP_ITERATIVE, (rvec, tvec)))
            if pose is not None:
                return pose

    seed = solve(cv2.SOLVEPNP_SQPNP)
    if seed is None:
        return None
    return validate(solve(cv2.SOLVEPNP_ITERATIVE, seed))


class PoseSmoother:
    """对旋转做最短弧插值，对平移做自适应指数平滑。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """丢弃历史，使下一次有效位姿直接通过。"""
        self._rotation: NDArray[np.float64] | None = None
        self._translation: NDArray[np.float64] | None = None

    @staticmethod
    def _weight(change: float, motion_scale: float) -> float:
        # 慢速时抑制抖动，大幅移动时提高当前帧权重。
        return 0.35 + 0.50 * min(change / motion_scale, 1.0)

    def update(self, pose: PoseEstimate) -> PoseEstimate:
        """平滑一帧有效位姿，并从平滑后的旋转重新计算欧拉角。"""
        rotation, _ = cv2.Rodrigues(pose.rvec)
        if self._rotation is None or self._translation is None:
            self._rotation = rotation
            self._translation = pose.tvec.copy()
            return pose

        delta_rotation, _ = cv2.Rodrigues(self._rotation.T @ rotation)
        weight_rotation = self._weight(float(np.linalg.norm(delta_rotation)), math.radians(12.0))
        step, _ = cv2.Rodrigues(weight_rotation * delta_rotation)
        rotation = self._rotation @ step

        delta_translation = pose.tvec - self._translation
        weight_translation = self._weight(float(np.linalg.norm(delta_translation)), 40.0)
        translation = self._translation + weight_translation * delta_translation

        self._rotation = rotation
        self._translation = translation
        rvec, _ = cv2.Rodrigues(rotation)
        return PoseEstimate(rvec, translation.copy(), rotation_matrix_to_euler(rotation))


def estimate_pose(
    mode: str,
    *,
    mp_transform_matrix: NDArray[np.float64] | None = None,
    landmarks_2d: NDArray[np.float32] | None = None,
    camera_matrix: NDArray[np.float64] | None = None,
    dist_coeffs: NDArray[np.float64] | None = None,
    prev_rvec: NDArray[np.float64] | None = None,
    prev_tvec: NDArray[np.float64] | None = None,
) -> PoseEstimate | None:
    """按策略选择位姿算法，缺少该策略的输入时返回 None。"""
    if mode == "mediapipe":
        if mp_transform_matrix is None:
            return None
        return mp_matrix_to_opencv_pose(mp_transform_matrix)
    if mode == "pnp_rigid":
        if landmarks_2d is None or camera_matrix is None or dist_coeffs is None:
            return None
        return solve_pnp_rigid_pose(landmarks_2d, camera_matrix, dist_coeffs, prev_rvec, prev_tvec)
    raise ValueError(f"不支持的 head_tracker.pose_mode：{mode!r}")
