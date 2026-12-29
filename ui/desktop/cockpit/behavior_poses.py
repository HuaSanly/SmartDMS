"""行为手势姿态库、左右手镜像对称解算、软限幅头部相对解算与解析防穿模净空约束。

设计原则：
1. 头部和躯干始终保持实时连续映射，绝不强行锁死头部角度；
2. 完整区分主驾解剖学左手（left）与右手（right），未参与动作的另一只手稳扶方向盘；
3. 玩手机等低位行为锚定在方向盘左右两侧后方净空区；
4. 接打电话、喝水、抽烟、进食、打哈欠、揉眼等面部交互行为，基于软限幅头部参考系
   解算相对位置，再经实时头部椭球、躯干圆柱与方向盘圆环的解析净空投影，确保零穿模；
5. 左右手抬起/放下均走各自外后侧绕开方向盘的二次贝塞尔过渡弧线。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin, sqrt
from typing import Literal

import numpy as np

from .geometry import (
    FOREARM_LEN, HEAD_PIVOT, NECK_PIVOT, TORSO_PIVOT, UPPER_ARM_LEN,
    WHEEL_GRIP_L, WHEEL_GRIP_R, unit,
)

AnchorMode = Literal["head", "cabin"]
HandSide = Literal["left", "right"]
RimTarget = Literal["arm", "head", "both"]
CalloutAnchor = Literal["hand", "mouth", "head"]

# 方向盘解析圆环几何（与 geometry.steering 严格一致）。
WHEEL_CENTER = np.array([0.0, 0.158, 0.322], dtype=float)
WHEEL_UP = unit(np.array([0.0, 1.0, 0.34], dtype=float))
WHEEL_RIGHT = np.array([1.0, 0.0, 0.0], dtype=float)
WHEEL_AXIS = np.cross(WHEEL_RIGHT, WHEEL_UP)
WHEEL_RADIUS = 0.158
WHEEL_TUBE_RADIUS = 0.019

# 头部绑定空间中的排斥椭球（含面颊/鼻梁/下巴与手掌半径安全余量）。
HEAD_CLEARANCE_CENTER = np.array([0.0, 0.348, -0.032], dtype=float)
HEAD_CLEARANCE_RADII = np.array([0.122, 0.152, 0.132], dtype=float)

# 躯干绑定空间中的安全圆柱排斥范围。
TORSO_CLEARANCE_CENTER_Z = -0.058
TORSO_CLEARANCE_RX = 0.205
TORSO_CLEARANCE_RZ = 0.138

# 方向盘排斥安全余量（轮缘半径 0.019 + 手腕/前臂半径安全余量）。
WHEEL_RIM_CLEARANCE = 0.052
WHEEL_DISC_AXIAL_CLEARANCE = 0.056

DEFAULT_POLE_LEFT = np.array([-0.46, -0.84, -0.24], dtype=float)
DEFAULT_POLE_RIGHT = np.array([0.46, -0.84, -0.24], dtype=float)
DEFAULT_HAND_UP_LEFT = np.array([-0.55, 0.80, -0.15], dtype=float)
DEFAULT_HAND_UP_RIGHT = np.array([0.55, 0.80, -0.15], dtype=float)

GESTURE_HOLD_SEC = 0.35
GESTURE_TRANSITION_SEC = 0.28
GESTURE_SWITCH_SEC = 0.22
HAND_SIDE_CONFIRM_SEC = 0.14


def hand_sign(hand: HandSide) -> float:
    return -1.0 if hand == "left" else 1.0


def default_pole(hand: HandSide) -> np.ndarray:
    return DEFAULT_POLE_LEFT.copy() if hand == "left" else DEFAULT_POLE_RIGHT.copy()


def default_hand_up(hand: HandSide) -> np.ndarray:
    return DEFAULT_HAND_UP_LEFT.copy() if hand == "left" else DEFAULT_HAND_UP_RIGHT.copy()


def wheel_grip(hand: HandSide) -> np.ndarray:
    return WHEEL_GRIP_L.copy() if hand == "left" else WHEEL_GRIP_R.copy()


def _mirror_vec(vec: tuple[float, float, float], hand: HandSide) -> np.ndarray:
    return np.array([hand_sign(hand) * vec[0], vec[1], vec[2]], dtype=float)


def _euler_matrix_deg(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = radians(rx_deg), radians(ry_deg), radians(rz_deg)
    cx, sx = cos(rx), sin(rx)
    cy, sy = cos(ry), sin(ry)
    cz, sz = cos(rz), sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return mz @ my @ mx


def _local_trs(pos: tuple[float, float, float], euler_deg: tuple[float, float, float]) -> np.ndarray:
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = _euler_matrix_deg(*euler_deg)
    mat[:3, 3] = np.asarray(pos, dtype=float)
    return mat


def _soft_clamp(value: float, low: float, high: float) -> float:
    """在区间 [low, high] 内保持近似线性、接近边界时用 tanh 平滑饱和。"""
    mid = 0.5 * (low + high)
    half = 0.5 * (high - low)
    if half <= 1e-9:
        return mid
    return float(mid + half * np.tanh((value - mid) / half))


def _quat_from_euler_deg(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg]) / 2.0
    x, y, z = sin(pitch), sin(yaw), sin(roll)
    a, b, c = cos(pitch), cos(yaw), cos(roll)
    return np.array([a * b * c + x * y * z, x * b * c - a * y * z,
                     a * y * c + x * b * z, a * b * z - x * y * c], dtype=float)


def _rotation_from_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def _euler_deg_from_rotation(r: np.ndarray) -> tuple[float, float, float]:
    """与 mapper.head_pose 的 Rz(roll) @ Ry(yaw) @ Rx(pitch) 保持一致的逆分解。"""
    cy = float(np.hypot(r[0, 0], r[1, 0]))
    yaw = float(np.arctan2(-r[2, 0], cy))
    if cy > 1e-8:
        pitch = float(np.arctan2(r[2, 1], r[2, 2]))
        roll = float(np.arctan2(r[1, 0], r[0, 0]))
    else:
        pitch = float(np.arctan2(-r[1, 2], r[1, 1]))
        roll = 0.0
    return float(np.degrees(yaw)), float(np.degrees(pitch)), float(np.degrees(roll))


def _slerp(q0: np.ndarray, q1: np.ndarray, w: float) -> np.ndarray:
    dot = float(q0 @ q1)
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        return unit(q0 + w * (q1 - q0))
    angle = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    return (sin((1.0 - w) * angle) * q0 + sin(w * angle) * q1) / sin(angle)


def _compute_head_bone(q_head: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """与 mapper.compute_avatar_bones 一致地计算头部矩阵，用于手部软限幅参考系。"""
    ox, _, oz = offset
    lean = np.array([0.85 * oz, 0.0, -0.85 * ox], dtype=float)
    angle = float(np.linalg.norm(lean))
    q_torso = np.r_[cos(angle / 2.0), unit(lean) * sin(angle / 2.0)]
    torso = _rotation_from_quat(q_torso)
    neck = _rotation_from_quat(_slerp(q_torso, q_head, 0.38))
    joint = TORSO_PIVOT + 0.42 * offset + torso @ (NECK_PIVOT - TORSO_PIVOT)
    rest = HEAD_PIVOT - NECK_PIVOT
    head_ref = np.array([0.0, 0.355, -0.040], dtype=float)
    residual = head_ref + offset - (joint + neck @ (head_ref - NECK_PIVOT))
    reach = 0.025 * np.tanh(float(np.linalg.norm(residual)) / 0.025) * unit(residual)
    neck = neck + np.outer(reach, rest) / float(rest @ rest)
    skull = joint + neck @ rest
    head_rot = _rotation_from_quat(q_head)
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = head_rot
    mat[:3, 3] = skull - head_rot @ HEAD_PIVOT
    return mat


@dataclass(frozen=True)
class BehaviorGestureSpec:
    """单个异常行为的固定手势原型（按右手基准标定，左手自动沿 YZ 平面精确镜像）。"""

    label: str
    cue: str
    priority: int
    anchor: AnchorMode
    wrist_target: tuple[float, float, float]
    pole_right: tuple[float, float, float]
    hand_up_right: tuple[float, float, float]
    via_offset_right: tuple[float, float, float] = (0.105, -0.020, -0.115)
    prop: str | None = None
    prop_local_pos: tuple[float, float, float] = (-0.018, -0.024, 0.056)
    prop_local_euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_bounds: tuple[float, float] = (-14.0, 26.0)
    pitch_bounds: tuple[float, float] = (-22.0, 16.0)
    roll_bounds: tuple[float, float] = (-12.0, 12.0)
    mouth_floor: float = 0.0
    eye_ceiling: float | None = None
    bob_amp: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bob_hz: float = 0.0
    rim_target: RimTarget = "arm"
    callout_anchor: CalloutAnchor = "hand"

    def wrist_target_for(self, hand: HandSide = "right") -> np.ndarray:
        return _mirror_vec(self.wrist_target, hand)

    def pole_for(self, hand: HandSide = "right") -> np.ndarray:
        return _mirror_vec(self.pole_right, hand)

    def hand_up_for(self, hand: HandSide = "right") -> np.ndarray:
        return _mirror_vec(self.hand_up_right, hand)

    def via_offset_for(self, hand: HandSide = "right") -> np.ndarray:
        return _mirror_vec(self.via_offset_right, hand)

    def bob_amp_for(self, hand: HandSide = "right") -> np.ndarray:
        return _mirror_vec(self.bob_amp, hand)

    def yaw_bounds_for(self, hand: HandSide = "right") -> tuple[float, float]:
        return (-self.yaw_bounds[1], -self.yaw_bounds[0]) if hand == "left" else self.yaw_bounds

    def roll_bounds_for(self, hand: HandSide = "right") -> tuple[float, float]:
        return (-self.roll_bounds[1], -self.roll_bounds[0]) if hand == "left" else self.roll_bounds

    def prop_local_matrix(self, hand: HandSide = "right") -> np.ndarray:
        px, py, pz = self.prop_local_pos
        rx, ry, rz = self.prop_local_euler_deg
        if hand == "left":
            return _local_trs((-px, py, pz), (rx, -ry, -rz))
        return _local_trs((px, py, pz), (rx, ry, rz))


GESTURE_SPECS: dict[str, BehaviorGestureSpec] = {
    "phone_call": BehaviorGestureSpec(
        label="phone_call",
        cue="ear",
        priority=100,
        anchor="head",
        # 肘部自然下垂贴近体侧，前臂向上举起，手掌与竖直手机紧贴同侧耳外安全净空。
        wrist_target=(0.156, 0.254, 0.018),
        pole_right=(0.38, -0.88, 0.28),
        hand_up_right=(0.94, 0.18, 0.28),
        via_offset_right=(0.125, -0.020, -0.120),
        prop="phone_call",
        prop_local_pos=(-0.012, -0.022, 0.060),
        prop_local_euler_deg=(90.0, 0.0, 0.0),
        yaw_bounds=(-12.0, 28.0),
        pitch_bounds=(-20.0, 16.0),
        roll_bounds=(-14.0, 14.0),
        rim_target="arm",
        callout_anchor="hand",
    ),
    "phone_use": BehaviorGestureSpec(
        label="phone_use",
        cue="phone",
        priority=90,
        anchor="cabin",
        # 固定于方向盘同侧后方、胸前净空区，左斜与正脸视角均清晰可见且绝不穿盘或大腿。
        wrist_target=(0.185, 0.128, 0.162),
        pole_right=(0.42, -0.87, 0.24),
        hand_up_right=(0.52, -0.66, 0.54),
        via_offset_right=(0.120, -0.020, -0.100),
        prop="phone_use",
        prop_local_pos=(-0.016, -0.024, 0.062),
        prop_local_euler_deg=(68.0, 16.0, -18.0),
        rim_target="arm",
        callout_anchor="hand",
    ),
    "drinking": BehaviorGestureSpec(
        label="drinking",
        cue="mouth",
        priority=80,
        anchor="head",
        # 肘部自然垂放，水杯举至嘴前同侧安全位置，瓶口向唇部方向微倾。
        wrist_target=(0.108, 0.228, 0.148),
        pole_right=(0.42, -0.86, 0.28),
        hand_up_right=(0.86, 0.12, 0.50),
        via_offset_right=(0.125, -0.020, -0.115),
        prop="cup",
        prop_local_pos=(-0.020, -0.032, 0.058),
        prop_local_euler_deg=(58.0, 0.0, -24.0),
        yaw_bounds=(-14.0, 24.0),
        pitch_bounds=(-24.0, 14.0),
        mouth_floor=0.38,
        bob_amp=(0.002, 0.005, -0.002),
        bob_hz=0.55,
        rim_target="both",
        callout_anchor="hand",
    ),
    "eating": BehaviorGestureSpec(
        label="eating",
        cue="mouth",
        priority=70,
        anchor="head",
        # 手掌抬至嘴前偏下安全区（高于方向盘上沿），清晰托举食物块。
        wrist_target=(0.104, 0.226, 0.138),
        pole_right=(0.40, -0.87, 0.28),
        hand_up_right=(0.68, -0.38, 0.62),
        via_offset_right=(0.120, -0.020, -0.115),
        prop="food",
        prop_local_pos=(-0.016, -0.026, 0.072),
        prop_local_euler_deg=(16.0, -12.0, 10.0),
        yaw_bounds=(-14.0, 24.0),
        pitch_bounds=(-18.0, 16.0),
        mouth_floor=0.50,
        bob_amp=(0.002, 0.004, -0.003),
        bob_hz=0.75,
        rim_target="both",
        callout_anchor="hand",
    ),
    "smoking": BehaviorGestureSpec(
        label="smoking",
        cue="mouth",
        priority=60,
        anchor="head",
        # 肘部自然下垂，手举至唇同侧安全位置，滤嘴端朝向嘴角、白烟身与余烬斜向外伸。
        wrist_target=(0.124, 0.228, 0.126),
        pole_right=(0.40, -0.87, 0.28),
        hand_up_right=(0.80, 0.22, 0.56),
        via_offset_right=(0.122, -0.018, -0.115),
        prop="cigarette",
        prop_local_pos=(-0.014, -0.014, 0.082),
        prop_local_euler_deg=(12.0, -118.0, 0.0),
        yaw_bounds=(-14.0, 26.0),
        pitch_bounds=(-18.0, 16.0),
        mouth_floor=0.22,
        bob_amp=(0.003, 0.004, 0.003),
        bob_hz=0.42,
        rim_target="both",
        callout_anchor="hand",
    ),
    "eye_rubbing": BehaviorGestureSpec(
        label="eye_rubbing",
        cue="visor",
        priority=50,
        anchor="head",
        # 肘部自然垂落体侧，手轻抬至同侧眼外前方安全间距，零穿眼。
        wrist_target=(0.126, 0.288, 0.124),
        pole_right=(0.44, -0.85, 0.28),
        hand_up_right=(0.56, 0.18, 0.80),
        via_offset_right=(0.125, -0.010, -0.115),
        prop=None,
        yaw_bounds=(-12.0, 24.0),
        pitch_bounds=(-18.0, 16.0),
        eye_ceiling=0.22,
        bob_amp=(0.005, 0.002, 0.0),
        bob_hz=1.45,
        rim_target="both",
        callout_anchor="head",
    ),
    "yawning": BehaviorGestureSpec(
        label="yawning",
        cue="mouth",
        priority=40,
        anchor="head",
        # 打哈欠：嘴部大张 + 肘部自然下垂、手轻抬至嘴前下方安全遮口，零接触不穿脸。
        wrist_target=(0.098, 0.206, 0.146),
        pole_right=(0.40, -0.87, 0.28),
        hand_up_right=(0.46, 0.14, 0.88),
        via_offset_right=(0.120, -0.025, -0.115),
        prop=None,
        yaw_bounds=(-14.0, 22.0),
        pitch_bounds=(-22.0, 14.0),
        mouth_floor=0.88,
        eye_ceiling=0.38,
        bob_amp=(0.0, 0.004, 0.002),
        bob_hz=0.45,
        rim_target="both",
        callout_anchor="mouth",
    ),
}


def select_primary_gesture_with_side(spatial_alerts) -> tuple[str, HandSide | None] | None:
    """从当前告警列表中按严重度与优先级选出主展示手势及其左右手归属。"""
    best: tuple[int, int, str, HandSide | None] | None = None
    for alert in spatial_alerts:
        spec = GESTURE_SPECS.get(alert.label)
        if spec is None:
            continue
        raw_side = getattr(alert, "hand_side", None)
        side: HandSide | None = raw_side if raw_side in ("left", "right") else None
        key = (0 if alert.tone == "danger" else 1, -spec.priority, spec.label)
        if best is None or key < best[:3]:
            best = (*key, side)
    return None if best is None else (best[2], best[3])


def select_primary_gesture(spatial_alerts) -> str | None:
    """从当前告警列表中按严重度与优先级选出主展示手势。"""
    selected = select_primary_gesture_with_side(spatial_alerts)
    return None if selected is None else selected[0]


def clamped_head_anchor(
    q_head: np.ndarray,
    offset: np.ndarray,
    spec: BehaviorGestureSpec,
    *,
    hand: HandSide = "right",
) -> np.ndarray:
    """从实时头姿构造软限幅头部参考矩阵：正常转头丝滑跟随，大角度/抖动时平滑钳位。"""
    r_live = _rotation_from_quat(q_head)
    yaw, pitch, roll = _euler_deg_from_rotation(r_live)
    yaw_lo, yaw_hi = spec.yaw_bounds_for(hand)
    roll_lo, roll_hi = spec.roll_bounds_for(hand)
    yaw_c = _soft_clamp(yaw, yaw_lo, yaw_hi)
    pitch_c = _soft_clamp(pitch, spec.pitch_bounds[0], spec.pitch_bounds[1])
    roll_c = _soft_clamp(roll, roll_lo, roll_hi)
    q_clamped = _quat_from_euler_deg(yaw_c, pitch_c, roll_c)
    off = np.asarray(offset, dtype=float)
    off_clamped = np.array([
        _soft_clamp(float(off[0]), -0.08, 0.08),
        _soft_clamp(float(off[1]), -0.06, 0.06),
        _soft_clamp(float(off[2]), -0.08, 0.06),
    ], dtype=float)
    return _compute_head_bone(q_clamped, off_clamped)


def distance_to_wheel_torus(point: np.ndarray) -> float:
    """计算空间点到方向盘握圈中心圆环的最短距离（减去管径即净空距离）。"""
    v = np.asarray(point, dtype=float) - WHEEL_CENTER
    axial = float(v @ WHEEL_AXIS)
    in_plane = v - axial * WHEEL_AXIS
    rad = float(np.linalg.norm(in_plane))
    if rad < 1e-8:
        return sqrt(WHEEL_RADIUS * WHEEL_RADIUS + axial * axial)
    closest = WHEEL_CENTER + (WHEEL_RADIUS / rad) * in_plane
    return float(np.linalg.norm(point - closest))


def head_ellipsoid_norm(point: np.ndarray, head_mat: np.ndarray) -> float:
    """返回空间点在实时头部排斥椭球中的归一化半径（>=1 表示位于安全包络之外）。"""
    r = head_mat[:3, :3]
    t = head_mat[:3, 3]
    local = r.T @ (np.asarray(point, dtype=float) - t)
    d = (local - HEAD_CLEARANCE_CENTER) / HEAD_CLEARANCE_RADII
    return float(np.linalg.norm(d))


def enforce_wrist_clearance(
    wrist: np.ndarray,
    shoulder: np.ndarray,
    torso_mat: np.ndarray,
    head_mat: np.ndarray,
    *,
    avoid_wheel: float = 1.0,
    hand: HandSide = "right",
) -> np.ndarray:
    """解析几何净空投影：保证左/右手腕远离实时头部椭球、躯干与方向盘圆环，且保持臂长可达。"""
    p = np.asarray(wrist, dtype=float).copy()
    sign = hand_sign(hand)
    head_r, head_t = head_mat[:3, :3], head_mat[:3, 3]
    torso_r, torso_t = torso_mat[:3, :3], torso_mat[:3, 3]
    max_reach = (UPPER_ARM_LEN + FOREARM_LEN) * 0.985
    min_reach = max(0.09, abs(UPPER_ARM_LEN - FOREARM_LEN) + 0.05)

    for _ in range(3):
        # 1. 实时头部排斥椭球（即使驾驶员大幅转头撞向手部，手部也会平滑外让，绝不穿脸）。
        loc_h = head_r.T @ (p - head_t)
        d_h = (loc_h - HEAD_CLEARANCE_CENTER) / HEAD_CLEARANCE_RADII
        norm_h = float(np.linalg.norm(d_h))
        if norm_h < 1.0:
            if norm_h < 1e-6:
                d_h = np.array([0.7 * sign, -0.2, 0.7], dtype=float)
                norm_h = float(np.linalg.norm(d_h))
            loc_h = HEAD_CLEARANCE_CENTER + (d_h / norm_h) * HEAD_CLEARANCE_RADII
            p = head_r @ loc_h + head_t

        # 2. 躯干圆柱排斥（避免前臂/手腕陷入胸腔）。
        loc_t = torso_r.T @ (p - torso_t)
        if -0.22 <= loc_t[1] <= 0.175:
            dx = loc_t[0] / TORSO_CLEARANCE_RX
            dz = (loc_t[2] - TORSO_CLEARANCE_CENTER_Z) / TORSO_CLEARANCE_RZ
            norm_t = float(np.hypot(dx, dz))
            if norm_t < 1.0:
                if norm_t < 1e-6:
                    dx, dz, norm_t = 0.6 * sign, 0.8, 1.0
                loc_t[0] = (dx / norm_t) * TORSO_CLEARANCE_RX
                loc_t[2] = TORSO_CLEARANCE_CENTER_Z + (dz / norm_t) * TORSO_CLEARANCE_RZ
                p = torso_r @ loc_t + torso_t

        # 3. 方向盘圆环与盘面排斥（仅在离开握持位时启用）。
        if avoid_wheel > 1e-3:
            v = p - WHEEL_CENTER
            axial = float(v @ WHEEL_AXIS)
            in_plane = v - axial * WHEEL_AXIS
            rad = float(np.linalg.norm(in_plane))
            radial_dir = in_plane / rad if rad > 1e-6 else np.array([sign, 0.0, 0.0], dtype=float)
            closest_ring = WHEEL_CENTER + WHEEL_RADIUS * radial_dir
            delta_ring = p - closest_ring
            dist_ring = float(np.linalg.norm(delta_ring))
            rim_min = WHEEL_RIM_CLEARANCE * avoid_wheel
            if dist_ring < rim_min:
                push_dir = delta_ring / dist_ring if dist_ring > 1e-6 else unit(np.array([0.5 * sign, 0.0, -0.86]))
                # 优先向驾驶员侧（-WHEEL_AXIS）与外侧推出，不把手臂推向风挡前侧。
                if push_dir @ WHEEL_AXIS > 0.35:
                    push_dir = unit(push_dir - (push_dir @ WHEEL_AXIS + 0.35) * WHEEL_AXIS)
                p = closest_ring + push_dir * rim_min
                v = p - WHEEL_CENTER
                axial = float(v @ WHEEL_AXIS)
                rad = float(np.linalg.norm(v - axial * WHEEL_AXIS))
            # 防止穿过方向盘辐条/中心气囊盘面。
            disc_min = WHEEL_DISC_AXIAL_CLEARANCE * avoid_wheel
            if rad < WHEEL_RADIUS + 0.015 and abs(axial) < disc_min:
                p = p - (axial + disc_min) * WHEEL_AXIS

        # 4. 臂长可达性限幅。
        delta_s = p - shoulder
        dist_s = float(np.linalg.norm(delta_s))
        if dist_s > max_reach:
            p = shoulder + (max_reach / dist_s) * delta_s
        elif dist_s < min_reach:
            dir_s = delta_s / dist_s if dist_s > 1e-6 else np.array([0.0, 0.0, 1.0])
            p = shoulder + min_reach * dir_s

    return p


def resolve_gesture_wrist(
    spec: BehaviorGestureSpec,
    q_head: np.ndarray,
    offset: np.ndarray,
    torso_mat: np.ndarray,
    head_mat: np.ndarray,
    shoulder: np.ndarray,
    time_sec: float,
    *,
    hand: HandSide = "right",
) -> np.ndarray:
    """计算单个行为在当前帧（左/右手）的防穿模手腕目标坐标。"""
    base = spec.wrist_target_for(hand)
    if spec.bob_hz > 0.0:
        phase = 2.0 * np.pi * spec.bob_hz * time_sec
        amp = spec.bob_amp_for(hand)
        base = base + amp * np.array([sin(phase), sin(phase), cos(phase)], dtype=float)

    if spec.anchor == "head":
        anchor = clamped_head_anchor(q_head, offset, spec, hand=hand)
        raw = anchor[:3, :3] @ base + anchor[:3, 3]
    else:
        # 座舱安全区锚定：仅叠加极小幅限幅躯干位移，完全免疫头部低头/晃动干扰。
        off = np.asarray(offset, dtype=float)
        damped_off = np.array([
            0.22 * _soft_clamp(float(off[0]), -0.06, 0.06),
            0.20 * _soft_clamp(float(off[1]), -0.05, 0.05),
            0.18 * _soft_clamp(float(off[2]), -0.06, 0.04),
        ], dtype=float)
        raw = base + damped_off

    return enforce_wrist_clearance(raw, shoulder, torso_mat, head_mat, avoid_wheel=1.0, hand=hand)


def bezier_wheel_transition(
    target_wrist: np.ndarray,
    blend: float,
    via_offset: tuple[float, float, float] | np.ndarray,
    shoulder: np.ndarray,
    torso_mat: np.ndarray,
    head_mat: np.ndarray,
    *,
    hand: HandSide = "right",
) -> np.ndarray:
    """从方向盘 9/3 点位经外后侧绕盘弧线平滑过渡至行为手势点，过渡中段自动避开轮缘。"""
    grip = wheel_grip(hand)
    t = float(np.clip(blend, 0.0, 1.0))
    if t <= 1e-6:
        return grip
    if t >= 1.0 - 1e-6:
        return target_wrist.copy()
    s = t * t * (3.0 - 2.0 * t)
    via = 0.5 * (grip + target_wrist) + np.asarray(via_offset, dtype=float)
    pos = ((1.0 - s) ** 2) * grip + 2.0 * (1.0 - s) * s * via + (s * s) * target_wrist
    # 离开方向盘握持区后逐步启用方向盘净空投影，防止过渡弧线刮擦轮缘。
    avoid = float(np.clip((s - 0.16) / 0.30, 0.0, 1.0))
    return enforce_wrist_clearance(pos, shoulder, torso_mat, head_mat, avoid_wheel=avoid, hand=hand)
