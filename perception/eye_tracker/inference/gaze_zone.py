"""将相对视线角映射到座舱区，并提供标定平面的射线求交。"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class GazeZones:
    """驾驶员右侧为正 Yaw，向下为正 Pitch；角度均相对于正视基线。"""

    road_yaw_deg: float = 18.0
    road_pitch_up_deg: float = 14.0
    road_pitch_down_deg: float = 12.0
    instrument_pitch_down_deg: float = 22.0
    mirror_yaw_min_deg: float = 22.0
    mirror_yaw_max_deg: float = 42.0
    driver_side: str = "left"

    def __post_init__(self) -> None:
        if not (
            0 < self.road_yaw_deg < self.mirror_yaw_min_deg < self.mirror_yaw_max_deg <= 90
            and 0 < self.road_pitch_up_deg < 90
            and 0 < self.road_pitch_down_deg < self.instrument_pitch_down_deg <= 90
            and self.driver_side in ("left", "right")
        ):
            raise ValueError("eye_tracker.gaze_zones 中的角度范围或驾驶位无效")

    def classify(self, yaw: float | None, pitch: float | None, *, valid: bool = True) -> str:
        """按相对角度分区，合法扫视区优先于邻近的离路区。"""
        if not valid or yaw is None or pitch is None or not (isfinite(yaw) and isfinite(pitch)):
            return "unknown"
        lateral = abs(yaw)
        passenger_yaw = yaw if self.driver_side == "left" else -yaw
        if lateral <= self.road_yaw_deg:
            if -self.road_pitch_up_deg <= pitch <= self.road_pitch_down_deg:
                return "road_ahead"
            if self.road_pitch_down_deg < pitch <= self.instrument_pitch_down_deg:
                return "instrument_cluster"
        if (0 <= passenger_yaw <= self.mirror_yaw_min_deg
                and -2 * self.road_pitch_up_deg <= pitch < -self.road_pitch_up_deg):
            return "rearview_mirror"
        if (self.mirror_yaw_min_deg <= lateral <= self.mirror_yaw_max_deg
                and -self.road_pitch_up_deg <= pitch <= self.road_pitch_down_deg):
            return "right_mirror" if yaw > 0 else "left_mirror"
        if lateral <= self.mirror_yaw_min_deg and pitch > self.instrument_pitch_down_deg:
            return "lap_phone_zone"
        if (self.road_yaw_deg < passenger_yaw <= self.mirror_yaw_max_deg
                and self.road_pitch_down_deg < pitch <= self.instrument_pitch_down_deg):
            return "center_console"
        if passenger_yaw > self.road_yaw_deg and (
            passenger_yaw > self.mirror_yaw_max_deg or pitch > self.instrument_pitch_down_deg
        ):
            return "passenger_side"
        return "off_road_other"


def intersect_gaze_plane(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    plane_point: tuple[float, float, float],
    plane_normal: tuple[float, float, float],
) -> tuple[float, float, float] | None:
    """在 OpenCV 相机系中求射线与标定平面的前向交点。"""
    start, ray, point, normal = np.asarray((origin, direction, plane_point, plane_normal))
    if not np.isfinite((start, ray, point, normal)).all():
        return None
    denominator = float(ray @ normal)
    if abs(denominator) <= 1e-8 * np.linalg.norm(ray) * np.linalg.norm(normal):
        return None
    travel = float((point - start) @ normal) / denominator
    return tuple(map(float, start + travel * ray)) if travel >= 0 else None
