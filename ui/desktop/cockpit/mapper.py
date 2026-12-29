"""把同一帧的上游读数映射到座舱。角度和位移插值只影响显示。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import acos, cos, exp, radians, sin, sqrt

import numpy as np

from ..session import GazeReadout, gaze_readout
from .behavior_poses import (
    DEFAULT_HAND_UP_RIGHT, DEFAULT_POLE_RIGHT, GESTURE_HOLD_SEC,
    GESTURE_SPECS, GESTURE_SWITCH_SEC, GESTURE_TRANSITION_SEC,
    bezier_wheel_transition, enforce_wrist_clearance, resolve_gesture_wrist,
    select_primary_gesture,
)
from .geometry import (
    DOME, DOME_RADIUS, EYES_BIND, FOREARM_LEN, HEAD_PIVOT, HEAD_REF, NECK_PIVOT,
    SHOULDER_L, SHOULDER_R, TORSO_PIVOT, UPPER_ARM_LEN, WHEEL_GRIP_L, WHEEL_GRIP_R,
    DriverSide, panels, unit,
)


def _vec(*values):
    return field(default_factory=lambda: np.array(values, dtype=float))


def _vector(value):
    if value is None:
        return None
    try:
        value = np.asarray(value, dtype=float).reshape(3)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value).all() else None


def rotation(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def head_pose(head, yaw_sign=1, pitch_sign=1):
    angles = head.get("euler_angles") or {}
    degrees = _vector([angles.get(key) for key in ("yaw", "pitch", "roll")])
    if degrees is None:
        rv = _vector(head.get("rvec"))
        if rv is None:
            return None
        half = np.linalg.norm(rv)/2
        matrix = rotation(np.r_[cos(half), unit(rv)*sin(half)])
        cy = np.hypot(matrix[0, 0], matrix[1, 0])
        yaw = np.arctan2(-matrix[2, 0], cy)
        pitch = (np.arctan2(matrix[2, 1], matrix[2, 2]) if cy > 1e-8
                 else np.arctan2(-matrix[1, 2], matrix[1, 1]))
        roll = np.arctan2(matrix[1, 0], matrix[0, 0]) if cy > 1e-8 else 0.
        degrees = np.degrees([yaw, pitch, roll])
    # 与 pose.rotation_matrix_to_euler 一致的 Rz @ Ry @ Rx。
    yaw, pitch, roll = np.radians(degrees * [yaw_sign, pitch_sign, yaw_sign]) / 2
    x, y, z = sin(pitch), sin(yaw), sin(roll)
    a, b, c = cos(pitch), cos(yaw), cos(roll)
    return degrees, np.array([a*b*c+x*y*z, x*b*c-a*y*z, a*y*c+x*b*z, a*b*z-x*y*c])


def slerp(q, target, weight):
    dot = q @ target
    if dot < 0:
        target, dot = -target, -dot
    if dot > .9995:
        return unit(q + weight*(target-q))
    angle = acos(dot)
    return (sin((1-weight)*angle)*q + sin(weight*angle)*target) / sin(angle)


def compute_avatar_bones(q_head, offset):
    """绑定空间中的三个蒙皮矩阵。子关节的位置只由父骨骼决定。"""
    offset = np.asarray(offset, float)
    ox, _, oz = offset
    lean = np.array([.85*oz, 0., -.85*ox])
    angle = np.linalg.norm(lean)
    q_torso = np.r_[cos(angle/2), unit(lean)*sin(angle/2)]
    torso = rotation(q_torso)
    # 在世界空间作最短弧插值，等价于在父坐标系中分配 38% 的相对转角。
    neck = rotation(slerp(q_torso, q_head, .38))
    joint = TORSO_PIVOT + .42*offset + torso @ (NECK_PIVOT-TORSO_PIVOT)
    rest = HEAD_PIVOT-NECK_PIVOT
    residual = HEAD_REF+offset - (joint + neck @ (HEAD_REF-NECK_PIVOT))
    reach = .025*np.tanh(np.linalg.norm(residual)/.025)*unit(residual)
    # 伸展写入颈骨的线性部分，颈根平移为零。上端和颅底使用同一个位置。
    neck += np.outer(reach, rest)/(rest @ rest)
    skull = joint + neck @ rest
    bones = np.tile(np.eye(4), (3, 1, 1))
    bones[:, :3, :3] = (torso, neck, rotation(q_head))
    pivots = np.array([TORSO_PIVOT, NECK_PIVOT, HEAD_PIVOT])
    bones[:, :3, 3] = [TORSO_PIVOT+.42*offset, joint, skull] - np.einsum(
        "ijk,ik->ij", bones[:, :3, :3], pivots)
    return bones


def _frame_along(z_dir: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    z = unit(z_dir)
    u = up_hint - (up_hint @ z) * z
    if np.linalg.norm(u) < 1e-6:
        fallback = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = fallback - (fallback @ z) * z
    y = unit(u)
    x = unit(np.cross(y, z))
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def solve_arm_ik(
    shoulder: np.ndarray,
    wrist_target: np.ndarray,
    torso_rot: np.ndarray,
    side: float,
    l1: float = UPPER_ARM_LEN,
    l2: float = FOREARM_LEN,
    *,
    pole: np.ndarray | None = None,
    hand_up: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """解析 2-Bone IK：保持肩->肘->腕精确闭合，输出绑定空间 3 骨蒙皮矩阵与手掌矩阵。"""
    s = np.asarray(shoulder, dtype=float)
    w = np.asarray(wrist_target, dtype=float)
    delta = w - s
    dist = float(np.linalg.norm(delta))
    max_reach = (l1 + l2) * 0.992
    min_reach = max(0.08, abs(l1 - l2) + 0.04)
    direction = unit(delta) if dist > 1e-6 else np.array([0.0, 0.0, 1.0])
    clamped = float(np.clip(dist, min_reach, max_reach))
    w_eff = s + direction * clamped

    cos_a = float(np.clip((l1 * l1 + clamped * clamped - l2 * l2) / (2.0 * l1 * clamped), -1.0, 1.0))
    sin_a = sqrt(max(0.0, 1.0 - cos_a * cos_a))
    pole_vec = (
        np.array([side * 0.46, -0.84, -0.24], dtype=float)
        if pole is None else np.asarray(pole, dtype=float)
    )
    bend = pole_vec - (pole_vec @ direction) * direction
    if np.linalg.norm(bend) < 1e-6:
        bend = np.array([side, -1.0, 0.0])
    bend = unit(bend)
    elbow = s + l1 * (cos_a * direction + sin_a * bend)

    upper_rot = _frame_along(elbow - s, -bend)
    fore_dir = unit(w_eff - elbow)
    hand_up_vec = (
        np.array([side * 0.55, 0.80, -0.15], dtype=float)
        if hand_up is None else np.asarray(hand_up, dtype=float)
    )
    fore_rot = _frame_along(fore_dir, hand_up_vec)

    bones = np.tile(np.eye(4), (3, 1, 1))
    # Bone 0: 跟随躯干旋转，锚定在肩关节原点 (0,0,0) -> s
    bones[0, :3, :3] = torso_rot
    bones[0, :3, 3] = s
    # Bone 1: 上臂，锚定在肩 (0,0,0) -> s，末端 (0,0,l1) -> elbow
    bones[1, :3, :3] = upper_rot
    bones[1, :3, 3] = s
    # Bone 2: 前臂，锚定在肘 (0,0,l1) -> elbow，末端 (0,0,l1+l2) -> w_eff
    bones[2, :3, :3] = fore_rot
    bones[2, :3, 3] = elbow - fore_rot @ np.array([0.0, 0.0, l1])

    hand_mat = np.eye(4)
    hand_mat[:3, :3] = fore_rot
    hand_mat[:3, 3] = w_eff
    return bones, hand_mat, elbow


def gaze_direction(yaw_deg, pitch_deg):
    # 相对视线已经包含头部转向。左右舵均以车辆右侧为正。
    y, p = radians(yaw_deg), radians(pitch_deg)
    return np.array([sin(y)*cos(p), -sin(p), cos(y)*cos(p)])


def intersect(origin, direction, zone, driver_side="left", visual_mirror=False):
    """射线与分区曲面求交。通用座舱与真实车内尺寸有差异，越界时吸附到面板边缘。"""
    panel = panels(driver_side, visual_mirror).get(zone)
    if panel is None:
        delta = origin - DOME
        b = delta @ direction
        t = -b + sqrt(max(0., b*b + DOME_RADIUS**2 - delta @ delta))
        point = origin + t*direction
        return point, unit(DOME-point)
    rel = origin-panel.center
    u0 = rel @ panel.u / (panel.u @ panel.u)
    du = direction @ panel.u / (panel.u @ panel.u)
    a = panel.bow * du*du
    b = direction @ panel.normal + 2*panel.bow*u0*du
    c = rel @ panel.normal - panel.bow*(1-u0*u0)
    if abs(a) < 1e-10:
        t = -c/b if abs(b) > 1e-9 else 0.
    else:
        root = sqrt(max(0., b*b-4*a*c))
        candidates = [v for v in ((-b+root)/(2*a), (-b-root)/(2*a)) if v > 0]
        # 曲面的无限延长线可能先与射线相交（尤其是近侧外后视镜）。
        v0 = rel @ panel.v / (panel.v @ panel.v)
        dv = direction @ panel.v / (panel.v @ panel.v)
        inside = [r for r in candidates if abs(u0+r*du) <= 1.000001 and abs(v0+r*dv) <= 1.000001]
        t = min(inside or candidates, default=0.)
    delta = rel + max(t, 0.)*direction
    u, v = np.clip([delta @ ax / (ax @ ax) for ax in (panel.u, panel.v)], -1., 1.)
    return panel.point(u, v), panel.facing(u)


@dataclass(frozen=True)
class SpatialAlert:
    label: str
    cue: str
    tone: str


_CUES = {"phone_call": "ear", "phone_use": "phone", "drinking": "mouth", "smoking": "mouth",
         "eating": "mouth", "yawning": "mouth", "eye_rubbing": "visor", "eyes_closed": "visor",
         "driver_interference": "wall", "possible_shove": "wall", "possible_fight": "wall"}


def alerts(state):
    active = {}
    for item in (*(state.get("behaviors") or ()), *(state.get("active_events") or ())):
        if not isinstance(item, Mapping):
            continue
        label = item.get("type") or item.get("label")
        cue = _CUES.get(label)
        if cue:
            danger = cue in ("wall", "visor") or item.get("level") in (2, 3, "high", "critical")
            if label not in active or danger:
                active[label] = SpatialAlert(label, cue, "danger" if danger else "warning")
    return tuple(sorted(active.values(), key=lambda a: a.tone != "danger"))


@dataclass
class CockpitState:
    quaternion: np.ndarray = _vec(1, 0, 0, 0)
    offset: np.ndarray = _vec(0, 0, 0)
    delta_mm: np.ndarray = _vec(0, 0, 0)
    angles: np.ndarray | None = None
    direction: np.ndarray = _vec(0, 0, 1)
    bones: np.ndarray = field(default_factory=lambda: np.tile(np.eye(4), (3, 1, 1)))
    arm_bones_left: np.ndarray = field(default_factory=lambda: np.tile(np.eye(4), (3, 1, 1)))
    arm_bones_right: np.ndarray = field(default_factory=lambda: np.tile(np.eye(4), (3, 1, 1)))
    hand_left_mat: np.ndarray = field(default_factory=lambda: np.eye(4))
    hand_right_mat: np.ndarray = field(default_factory=lambda: np.eye(4))
    wrist_left: np.ndarray = field(default_factory=WHEEL_GRIP_L.copy)
    wrist_right: np.ndarray = field(default_factory=WHEEL_GRIP_R.copy)
    hand_prop: str | None = None
    prop_mat: np.ndarray = field(default_factory=lambda: np.eye(4))
    active_behavior: str | None = None
    gesture_blend: float = 0.0
    origin: np.ndarray = field(default_factory=EYES_BIND.copy)
    hit_point: np.ndarray = _vec(0, .36, 1)
    hit_normal: np.ndarray = _vec(0, 0, -1)
    zone: str | None = None
    zone_caption: str = "待检测"
    zone_dwell_sec: float = 0.0
    gaze_trail: tuple[tuple[np.ndarray, float], ...] = ()
    outside_mirror: bool = False
    tone: str = "idle"
    color: np.ndarray = _vec(.0, .478, .510)
    gaze_alpha: float = 0.
    eye_open: float = 1.
    eye_alert: float = 0.
    mouth_open: float = .12
    ghost: float = 1.
    time_sec: float = 0.
    driver_lock_mode: str = "searching"
    spatial_alerts: tuple[SpatialAlert, ...] = ()


COLORS = {"normal": (.000,.478,.510), "idle": (.45,.50,.56),
          "warning": (.860,.530,.060), "danger": (.780,.165,.225)}


class CockpitSmoother:
    """推理帧更新中性参考；显示帧在最新目标之间作最短弧插值。"""

    def __init__(self, driver_side: DriverSide = "left", yaw_sign=1, pitch_sign=1, *, visual_mirror=False):
        self.visual_mirror = visual_mirror
        self.driver_side = driver_side
        self.yaw_sign, self.pitch_sign = yaw_sign, pitch_sign
        self.current, self.target = CockpitState(), CockpitState()
        self._trail: list[list] = []
        self._trail_accum = 0.0
        self._dwell_zone: str | None = None
        self._dwell_sec = 0.0
        self._gesture_label: str | None = None
        self._gesture_hold_sec = 0.0
        self._gesture_blend = 0.0
        self._switch_from_wrist: np.ndarray | None = None
        self._switch_from_pole: np.ndarray | None = None
        self._switch_from_up: np.ndarray | None = None
        self._switch_t = 1.0
        self._right_pole = DEFAULT_POLE_RIGHT.copy()
        self._right_hand_up = DEFAULT_HAND_UP_RIGHT.copy()
        self.driver_id = None
        self.reset_neutral_pose()
        self.step(0.0)

    def reset_neutral_pose(self):
        self.tvec_ref = None
        self.samples = []
        self.target.offset.fill(0)
        self.target.delta_mm.fill(0)

    def set_target(self, raw_state: Mapping, gaze: GazeReadout | None = None):
        state = raw_state
        gaze = gaze if gaze is not None else gaze_readout(state)
        head = state.get("head") or {}
        eye = state.get("eye_gaze") or {}
        observation = state.get("behavior_observation") or {}
        driver_id = observation.get("driver_id")
        lock_state = state.get("driver_lock_state")
        if lock_state == "unlocked":
            locked = "searching"
        elif lock_state in ("locked_known", "locked_stranger"):
            visible = (head.get("detected") or observation.get("driver_visible")
                       or observation.get("driver_lock") == "locked")
            locked = "locked" if state.get("driver_tracked", visible) else "lost"
        else:
            locked = observation.get("driver_lock") or ("locked" if head.get("detected") else "searching")
        target = CockpitState(driver_lock_mode=locked, ghost=float(locked in ("searching", "lost")))
        if locked == "locked" and (self.target.driver_lock_mode != locked or driver_id != self.driver_id):
            self.reset_neutral_pose()
        self.driver_id = driver_id
        mirror = -1 if self.visual_mirror and self.driver_side == "left" else 1
        pose = head_pose(head, mirror*self.yaw_sign, self.pitch_sign) if head.get("detected") else None
        target.spatial_alerts = alerts(state)
        if pose is not None and locked == "locked":
            target.angles, target.quaternion = pose
            tv = _vector(head.get("tvec"))
            if tv is not None:
                stable = max(abs(target.angles[:2])) < 15
                if stable and len(self.samples) < 15:
                    self.samples.append(tv.copy())
                    self.tvec_ref = np.median(self.samples, axis=0)
                elif (stable and self.tvec_ref is not None
                      and not (target.spatial_alerts or gaze.warning or eye.get("eyes_closed"))):
                    if np.linalg.norm(tv-self.tvec_ref) < 60:
                        self.tvec_ref += .005*(tv-self.tvec_ref)
                if self.tvec_ref is not None:
                    target.delta_mm = tv-self.tvec_ref
                    limit = np.array([.14,.10,.16])
                    target.offset = limit*np.tanh(target.delta_mm*[-mirror*self.yaw_sign,-1,-1]/(1000*limit))
        target.zone, target.outside_mirror = gaze.zone, gaze.outside_mirror
        target.zone_caption = gaze.caption
        target.tone = "warning" if gaze.warning else "normal" if gaze.zone else "idle"
        target.color = np.array(COLORS[target.tone])
        yaw, pitch = (eye.get("gaze_yaw_rel_deg"), eye.get("gaze_pitch_rel_deg"))
        if (locked == "locked" and gaze.zone and eye.get("gaze_valid") and
                yaw is not None and pitch is not None and np.isfinite([yaw, pitch]).all()):
            target.direction = gaze_direction(mirror*yaw, pitch)
            target.gaze_alpha = 1.
        closed = bool(eye.get("eyes_closed"))
        ear, mar = eye.get("ear_avg"), eye.get("mar")
        if ear is not None and np.isfinite(ear):
            target.eye_open = float(np.clip((ear-.10)/.21, 0, 1))
        if closed:
            target.eye_open = 0.
        metrics = (state.get("fatigue") or {}).get("metrics") or {}
        prolonged = (metrics.get("current_eye_closure_sec") or 0) >= .45
        target.eye_alert = float(prolonged or any(a.cue == "visor" for a in target.spatial_alerts))
        if mar is not None and np.isfinite(mar):
            target.mouth_open = float(np.clip(mar + .55*max(0., mar-.5), 0, 1))
        self.target = target
        return target

    def step(self, dt_sec):
        s, t = self.current, self.target
        dt = max(0., dt_sec)
        k = 1-exp(-dt/(.09 if t.ghost else .066))
        s.time_sec += dt
        s.offset += k*(t.offset-s.offset)
        s.quaternion = slerp(s.quaternion, t.quaternion, k)
        s.bones = compute_avatar_bones(s.quaternion, s.offset)
        s.origin = s.bones[2, :3, :3] @ EYES_BIND + s.bones[2, :3, 3]

        # 解析双臂 2-Bone IK：头部保持实时连续映射；右手按固定行为手势库 + 软限幅头部相对解算 +
        # 绕盘贝塞尔弧线 + 解析净空投影驱动，消除穿模与抖动。
        torso_mat, head_mat = s.bones[0], s.bones[2]
        sh_l = torso_mat[:3, :3] @ SHOULDER_L + torso_mat[:3, 3]
        sh_r = torso_mat[:3, :3] @ SHOULDER_R + torso_mat[:3, 3]
        target_l = WHEEL_GRIP_L.copy()

        requested = select_primary_gesture(t.spatial_alerts) if t.ghost < 0.5 else None
        if t.ghost >= 0.5:
            self._gesture_hold_sec = 0.0
            self._gesture_blend = max(0.0, self._gesture_blend - dt / GESTURE_TRANSITION_SEC)
            if self._gesture_blend <= 1e-6:
                self._gesture_label = None
                self._switch_from_wrist = None
        elif requested is not None:
            self._gesture_hold_sec = GESTURE_HOLD_SEC
            if requested != self._gesture_label:
                if self._gesture_label is not None and self._gesture_blend > 0.08:
                    self._switch_from_wrist = s.wrist_right.copy()
                    self._switch_from_pole = self._right_pole.copy()
                    self._switch_from_up = self._right_hand_up.copy()
                    self._switch_t = 0.0
                else:
                    self._switch_from_wrist = None
                    self._switch_t = 1.0
                self._gesture_label = requested
            self._gesture_blend = min(1.0, self._gesture_blend + dt / GESTURE_TRANSITION_SEC)
        elif self._gesture_label is not None:
            if self._gesture_hold_sec > 0.0:
                self._gesture_hold_sec = max(0.0, self._gesture_hold_sec - dt)
            else:
                self._gesture_blend = max(0.0, self._gesture_blend - dt / GESTURE_TRANSITION_SEC)
                if self._gesture_blend <= 1e-6:
                    self._gesture_label = None
                    self._switch_from_wrist = None

        spec = GESTURE_SPECS.get(self._gesture_label) if self._gesture_label else None
        blend = self._gesture_blend
        smooth_b = blend * blend * (3.0 - 2.0 * blend)
        if spec is not None and blend > 1e-6:
            resolved_wrist = resolve_gesture_wrist(
                spec, s.quaternion, s.offset, torso_mat, head_mat, sh_r, s.time_sec,
            )
            desired_wrist = bezier_wheel_transition(
                resolved_wrist, blend, spec.via_offset_right, sh_r, torso_mat, head_mat,
            )
            desired_pole = unit(
                (1.0 - smooth_b) * DEFAULT_POLE_RIGHT
                + smooth_b * np.asarray(spec.pole_right, dtype=float)
            )
            desired_up = unit(
                (1.0 - smooth_b) * DEFAULT_HAND_UP_RIGHT
                + smooth_b * np.asarray(spec.hand_up_right, dtype=float)
            )
            if self._switch_from_wrist is not None and self._switch_t < 1.0:
                self._switch_t = min(1.0, self._switch_t + dt / GESTURE_SWITCH_SEC)
                sw = self._switch_t * self._switch_t * (3.0 - 2.0 * self._switch_t)
                desired_wrist = (1.0 - sw) * self._switch_from_wrist + sw * desired_wrist
                desired_wrist = enforce_wrist_clearance(
                    desired_wrist, sh_r, torso_mat, head_mat, avoid_wheel=smooth_b,
                )
                desired_pole = unit((1.0 - sw) * self._switch_from_pole + sw * desired_pole)
                desired_up = unit((1.0 - sw) * self._switch_from_up + sw * desired_up)
                if self._switch_t >= 1.0:
                    self._switch_from_wrist = None
            s.wrist_right = desired_wrist
            self._right_pole = desired_pole
            self._right_hand_up = desired_up
            hand_prop = spec.prop if (spec.prop is not None and blend >= 0.42) else None
        else:
            s.wrist_right = WHEEL_GRIP_R.copy()
            self._right_pole = DEFAULT_POLE_RIGHT.copy()
            self._right_hand_up = DEFAULT_HAND_UP_RIGHT.copy()
            hand_prop = None

        k_hand = 1.0 - exp(-dt / 0.14)
        s.wrist_left = s.wrist_left + k_hand * (target_l - s.wrist_left)
        s.hand_prop = hand_prop
        s.active_behavior = self._gesture_label if blend > 1e-6 else None
        s.gesture_blend = blend
        s.arm_bones_left, s.hand_left_mat, _ = solve_arm_ik(sh_l, s.wrist_left, torso_mat[:3, :3], -1.0)
        s.arm_bones_right, s.hand_right_mat, _ = solve_arm_ik(
            sh_r, s.wrist_right, torso_mat[:3, :3], 1.0,
            pole=self._right_pole, hand_up=self._right_hand_up,
        )
        if spec is not None and hand_prop is not None:
            s.prop_mat = s.hand_right_mat @ spec.prop_local_matrix()
        else:
            s.prop_mat = np.eye(4)
        if t.gaze_alpha:
            s.direction = unit(s.direction*(1-k) + t.direction*k)
            zone = "off_road_other" if t.outside_mirror else t.zone
            point, normal = intersect(s.origin, s.direction, zone, self.driver_side, self.visual_mirror)
            # 在同一曲面上用平滑后的射线求交，准星不会漂离玻璃。
            s.hit_point, s.hit_normal = point, normal

        # 记录最近 1.5 秒落点余晖轨迹与当前分区停留时长。
        if dt > 0.0:
            for item in self._trail:
                item[1] += dt
            self._trail = [item for item in self._trail if item[1] < 1.5]
            if t.gaze_alpha > 0.35 and s.gaze_alpha > 0.25:
                self._trail_accum += dt
                if self._trail_accum >= 0.045:
                    self._trail_accum = 0.0
                    if not self._trail or np.linalg.norm(s.hit_point - self._trail[-1][0]) > 0.004:
                        self._trail.append([s.hit_point.copy(), 0.0])
                        if len(self._trail) > 36:
                            self._trail.pop(0)
            else:
                self._trail_accum = 0.0
            active_zone = t.zone if t.gaze_alpha > 0.2 else None
            if active_zone is not None and active_zone == self._dwell_zone:
                self._dwell_sec += dt
            else:
                self._dwell_zone = active_zone
                self._dwell_sec = 0.0
        s.gaze_trail = tuple((pt, age) for pt, age in self._trail)
        s.zone_dwell_sec = self._dwell_sec
        s.zone_caption = t.zone_caption
        target_eye = t.eye_open
        target_mouth = t.mouth_open
        if spec is not None and smooth_b > 1e-4:
            if spec.mouth_floor > 0.0:
                target_mouth = max(target_mouth, smooth_b * spec.mouth_floor)
            if spec.eye_ceiling is not None:
                target_eye = min(target_eye, (1.0 - smooth_b) * target_eye + smooth_b * spec.eye_ceiling)
        s.eye_open = s.eye_open + k * (target_eye - s.eye_open)
        s.mouth_open = s.mouth_open + k * (target_mouth - s.mouth_open)
        for key in ("eye_alert", "gaze_alpha"):
            setattr(s, key, getattr(s, key) + k*(getattr(t, key)-getattr(s, key)))
        s.ghost = s.ghost + k*(1-s.ghost) if t.ghost else 0.
        s.color += k*(t.color-s.color)
        s.zone, s.tone, s.outside_mirror = t.zone, t.tone, t.outside_mirror
        s.driver_lock_mode, s.spatial_alerts = t.driver_lock_mode, t.spatial_alerts
        s.angles, s.delta_mm = t.angles, t.delta_mm
        return s

