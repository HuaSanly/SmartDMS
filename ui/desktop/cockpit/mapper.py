"""把同一帧的上游读数映射到座舱。角度和位移插值只影响显示。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import acos, cos, exp, radians, sin, sqrt

import numpy as np

from ..session import GazeReadout, gaze_readout
from .behavior_poses import (
    GESTURE_HOLD_SEC, GESTURE_SPECS, GESTURE_SWITCH_SEC, GESTURE_TRANSITION_SEC,
    HAND_SIDE_CONFIRM_SEC, HandSide, bezier_wheel_transition, default_hand_up,
    default_pole, enforce_wrist_clearance, resolve_gesture_wrist,
    select_primary_gesture_with_side, wheel_grip,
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
    hand_side: HandSide | None = None


_CUES = {"phone_call": "ear", "phone_use": "phone", "drinking": "mouth", "smoking": "mouth",
         "eating": "mouth", "yawning": "mouth", "eye_rubbing": "visor", "eyes_closed": "visor",
         "driver_interference": "wall", "possible_shove": "wall", "possible_fight": "wall"}


def _box_x_bounds(box) -> tuple[float, float] | None:
    if box is None:
        return None
    try:
        x1, _, x2, _ = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if not np.isfinite([x1, x2]).all() or x2 <= x1:
        return None
    return x1, x2


def _infer_hand_side(item: Mapping, label: str, behavior_meta: Mapping, ref_box, yaw_sign: int) -> HandSide | None:
    explicit = item.get("hand_side")
    if explicit in ("left", "right"):
        return explicit
    meta = behavior_meta.get(label)
    if isinstance(meta, Mapping) and meta.get("hand_side") in ("left", "right"):
        return meta["hand_side"]
    item_bounds = _box_x_bounds(item.get("bbox"))
    ref_bounds = _box_x_bounds(ref_box)
    if item_bounds is None or ref_bounds is None:
        return None
    ref_cx = 0.5 * (ref_bounds[0] + ref_bounds[1])
    ref_w = ref_bounds[1] - ref_bounds[0]
    item_cx = 0.5 * (item_bounds[0] + item_bounds[1])
    if abs(item_cx - ref_cx) < 0.08 * ref_w:
        return None
    # 非镜像面向主驾摄像头（yaw_sign=1）：画面右侧 (+x) 为主驾左手，画面左侧 (-x) 为主驾右手。
    return "left" if (item_cx - ref_cx) * yaw_sign > 0 else "right"


def alerts(state, *, yaw_sign: int = 1):
    active: dict[str, SpatialAlert] = {}
    observation = state.get("behavior_observation") or {}
    behavior_meta = observation.get("behavior_meta") if isinstance(observation, Mapping) else None
    behavior_meta = behavior_meta if isinstance(behavior_meta, Mapping) else {}
    head = state.get("head") or {}
    ref_box = head.get("face_bbox") if isinstance(head, Mapping) else None
    if ref_box is None and isinstance(observation, Mapping):
        ref_box = observation.get("driver_bbox")
    for item in (*(state.get("behaviors") or ()), *(state.get("active_events") or ())):
        if not isinstance(item, Mapping):
            continue
        label = item.get("type") or item.get("label")
        cue = _CUES.get(label)
        if cue:
            danger = cue in ("wall", "visor") or item.get("level") in (2, 3, "high", "critical")
            side = _infer_hand_side(item, label, behavior_meta, ref_box, yaw_sign)
            prev = active.get(label)
            merged_side = side or (prev.hand_side if prev is not None else None)
            if prev is None or danger or (merged_side and prev.hand_side != merged_side):
                tone = "danger" if (danger or (prev is not None and prev.tone == "danger")) else "warning"
                active[label] = SpatialAlert(label, cue, tone, merged_side)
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
    active_hand: HandSide | None = None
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


@dataclass
class _ArmGestureChannel:
    side: HandSide
    label: str | None = None
    hold_sec: float = 0.0
    blend: float = 0.0
    switch_from_wrist: np.ndarray | None = None
    switch_from_pole: np.ndarray | None = None
    switch_from_up: np.ndarray | None = None
    switch_t: float = 1.0
    pole: np.ndarray = field(default_factory=lambda: np.zeros(3))
    hand_up: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        self.pole = default_pole(self.side)
        self.hand_up = default_hand_up(self.side)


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
        self._arm_channels: dict[HandSide, _ArmGestureChannel] = {
            "left": _ArmGestureChannel("left"),
            "right": _ArmGestureChannel("right"),
        }
        self._active_hand_pref: HandSide | None = None
        self._pending_hand: HandSide | None = None
        self._pending_hand_sec = 0.0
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
        target.spatial_alerts = alerts(state, yaw_sign=self.yaw_sign)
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

        # 解析双臂 2-Bone IK：头部保持实时连续映射；左右双臂对称支持固定行为手势库 +
        # 软限幅头部相对解算 + 绕盘贝塞尔弧线 + 解析净空投影，另一只手稳扶方向盘。
        torso_mat, head_mat = s.bones[0], s.bones[2]
        shoulders: dict[HandSide, np.ndarray] = {
            "left": torso_mat[:3, :3] @ SHOULDER_L + torso_mat[:3, 3],
            "right": torso_mat[:3, :3] @ SHOULDER_R + torso_mat[:3, 3],
        }
        selected = select_primary_gesture_with_side(t.spatial_alerts) if t.ghost < 0.5 else None
        req_by_side: dict[HandSide, str | None] = {"left": None, "right": None}
        if selected is not None:
            req_label, req_side = selected
            cur_hand = self._active_hand_pref
            cur_ch = self._arm_channels[cur_hand] if cur_hand is not None else None
            if req_side is None:
                chosen: HandSide = (
                    cur_hand if (cur_hand is not None and cur_ch.label == req_label and cur_ch.blend > 0.05)
                    else "right"
                )
                self._pending_hand = None
                self._pending_hand_sec = 0.0
            elif cur_hand is not None and cur_ch.label == req_label and cur_ch.blend > 0.08 and req_side != cur_hand:
                # 同一行为在中线附近短暂左右跳变时做防抖确认，避免道具瞬间左右瞬移。
                if self._pending_hand == req_side:
                    self._pending_hand_sec += dt
                else:
                    self._pending_hand = req_side
                    self._pending_hand_sec = dt
                if self._pending_hand_sec >= HAND_SIDE_CONFIRM_SEC:
                    chosen = req_side
                    cur_ch.hold_sec = 0.0
                    self._pending_hand = None
                    self._pending_hand_sec = 0.0
                else:
                    chosen = cur_hand
            else:
                chosen = req_side
                if cur_hand is not None and cur_hand != chosen:
                    self._arm_channels[cur_hand].hold_sec = 0.0
                self._pending_hand = None
                self._pending_hand_sec = 0.0
            self._active_hand_pref = chosen
            req_by_side[chosen] = req_label
        else:
            self._pending_hand = None
            self._pending_hand_sec = 0.0

        def step_channel(ch: _ArmGestureChannel, req_label: str | None, cur_wrist: np.ndarray) -> np.ndarray:
            if t.ghost >= 0.5:
                ch.hold_sec = 0.0
                ch.blend = max(0.0, ch.blend - dt / GESTURE_TRANSITION_SEC)
                if ch.blend <= 1e-6:
                    ch.label = None
                    ch.switch_from_wrist = None
            elif req_label is not None:
                ch.hold_sec = GESTURE_HOLD_SEC
                if req_label != ch.label:
                    if ch.label is not None and ch.blend > 0.08:
                        ch.switch_from_wrist = cur_wrist.copy()
                        ch.switch_from_pole = ch.pole.copy()
                        ch.switch_from_up = ch.hand_up.copy()
                        ch.switch_t = 0.0
                    else:
                        ch.switch_from_wrist = None
                        ch.switch_t = 1.0
                    ch.label = req_label
                ch.blend = min(1.0, ch.blend + dt / GESTURE_TRANSITION_SEC)
            elif ch.label is not None:
                if ch.hold_sec > 0.0:
                    ch.hold_sec = max(0.0, ch.hold_sec - dt)
                else:
                    ch.blend = max(0.0, ch.blend - dt / GESTURE_TRANSITION_SEC)
                    if ch.blend <= 1e-6:
                        ch.label = None
                        ch.switch_from_wrist = None

            ch_spec = GESTURE_SPECS.get(ch.label) if ch.label else None
            b = ch.blend
            sb = b * b * (3.0 - 2.0 * b)
            sh = shoulders[ch.side]
            if ch_spec is not None and b > 1e-6:
                resolved = resolve_gesture_wrist(
                    ch_spec, s.quaternion, s.offset, torso_mat, head_mat, sh, s.time_sec, hand=ch.side,
                )
                desired_w = bezier_wheel_transition(
                    resolved, b, ch_spec.via_offset_for(ch.side), sh, torso_mat, head_mat, hand=ch.side,
                )
                desired_p = unit((1.0 - sb) * default_pole(ch.side) + sb * ch_spec.pole_for(ch.side))
                desired_u = unit((1.0 - sb) * default_hand_up(ch.side) + sb * ch_spec.hand_up_for(ch.side))
                if ch.switch_from_wrist is not None and ch.switch_t < 1.0:
                    ch.switch_t = min(1.0, ch.switch_t + dt / GESTURE_SWITCH_SEC)
                    sw = ch.switch_t * ch.switch_t * (3.0 - 2.0 * ch.switch_t)
                    desired_w = (1.0 - sw) * ch.switch_from_wrist + sw * desired_w
                    desired_w = enforce_wrist_clearance(
                        desired_w, sh, torso_mat, head_mat, avoid_wheel=sb, hand=ch.side,
                    )
                    desired_p = unit((1.0 - sw) * ch.switch_from_pole + sw * desired_p)
                    desired_u = unit((1.0 - sw) * ch.switch_from_up + sw * desired_u)
                    if ch.switch_t >= 1.0:
                        ch.switch_from_wrist = None
                ch.pole = desired_p
                ch.hand_up = desired_u
                return desired_w
            ch.pole = default_pole(ch.side)
            ch.hand_up = default_hand_up(ch.side)
            return wheel_grip(ch.side)

        ch_l, ch_r = self._arm_channels["left"], self._arm_channels["right"]
        s.wrist_left = step_channel(ch_l, req_by_side["left"], s.wrist_left)
        s.wrist_right = step_channel(ch_r, req_by_side["right"], s.wrist_right)
        s.arm_bones_left, s.hand_left_mat, _ = solve_arm_ik(
            shoulders["left"], s.wrist_left, torso_mat[:3, :3], -1.0,
            pole=ch_l.pole, hand_up=ch_l.hand_up,
        )
        s.arm_bones_right, s.hand_right_mat, _ = solve_arm_ik(
            shoulders["right"], s.wrist_right, torso_mat[:3, :3], 1.0,
            pole=ch_r.pole, hand_up=ch_r.hand_up,
        )

        # 选择当前主导手势臂驱动道具挂点、表情联动与高亮部位。
        primary_ch: _ArmGestureChannel | None = None
        if req_by_side["left"] is not None:
            primary_ch = ch_l
        elif req_by_side["right"] is not None:
            primary_ch = ch_r
        elif ch_l.blend > 1e-6 or ch_r.blend > 1e-6:
            primary_ch = ch_l if ch_l.blend > ch_r.blend else ch_r
        else:
            self._active_hand_pref = None

        spec = GESTURE_SPECS.get(primary_ch.label) if (primary_ch and primary_ch.label) else None
        blend = primary_ch.blend if primary_ch is not None else 0.0
        smooth_b = blend * blend * (3.0 - 2.0 * blend)
        if primary_ch is not None and spec is not None and blend > 1e-6:
            hand_prop = spec.prop if (spec.prop is not None and blend >= 0.42) else None
            s.active_behavior = primary_ch.label
            s.active_hand = primary_ch.side
            s.gesture_blend = blend
            s.hand_prop = hand_prop
            if hand_prop is not None:
                hand_mat = s.hand_left_mat if primary_ch.side == "left" else s.hand_right_mat
                s.prop_mat = hand_mat @ spec.prop_local_matrix(primary_ch.side)
            else:
                s.prop_mat = np.eye(4)
        else:
            s.active_behavior = None
            s.active_hand = None
            s.gesture_blend = 0.0
            s.hand_prop = None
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

