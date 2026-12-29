"""将逐帧状态整理为会话快照，不参与行为判定或风险分级。"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite
from typing import Any

from perception.eye_tracker.inference import GazeZones

LABELS = {
    "eyes_closed": "持续闭眼", "yawning": "打哈欠", "gaze_off_road": "视线偏离",
    "head_down": "低头", "phone_use": "使用手机", "phone_call": "接打电话",
    "gaze_down": "视线向下", "head_turn_left": "向左转头", "head_turn_right": "向右转头",
    "look_left": "向左看", "look_right": "向右看", "drinking": "喝水", "eating": "进食",
    "eye_rubbing": "揉眼", "smoking": "吸烟", "driver_interference": "驾驶干扰",
    "possible_shove": "疑似推搡", "possible_fight": "疑似冲突",
}
ZONES = {
    "road_ahead": "正前方", "instrument_cluster": "仪表盘", "rearview_mirror": "车内后视镜",
    "right_mirror": "右后视镜", "left_mirror": "左后视镜", "lap_phone_zone": "下方区域",
    "center_console": "中控台", "passenger_side": "副驾侧", "off_road_other": "道路以外",
}
_GAZE_REASONS = {
    "gaze_disabled": "视线估计已关闭", "no_face": "未检测到人脸",
    "eyes_closed": "双眼闭合", "eye_occluded": "眼部遮挡",
    "face_too_small": "人脸过小", "extreme_head_pose": "头部角度过大",
    "eye_roi_missing": "未定位到双眼", "low_conf": "视线置信度不足",
    "drinking_head_back": "仰头喝水", "gaze_unavailable": "视线暂不可用",
}


@dataclass(frozen=True)
class GazeReadout:
    """同一帧的座舱分区、中文提示与置信度。未定位时不保留上帧结果。"""

    zone: str | None = None
    caption: str = "待检测"
    confidence: float | None = None
    outside_mirror: bool = False

    @property
    def warning(self) -> bool:
        return self.outside_mirror or self.zone == "off_road_other"


def gaze_readout(state: Mapping[str, Any], unavailable: str | None = None, *,
                 zones: GazeZones = GazeZones()) -> GazeReadout:
    """按驾驶员视角细化镜外提示，保留上游分区供检测和决策使用。"""
    if unavailable:
        return GazeReadout(caption=unavailable)
    head = state.get("head") or {}
    eye = state.get("eye_gaze") or {}
    if head.get("detected") is False:
        return GazeReadout(caption="未检测到人脸")
    if not eye.get("gaze_valid"):
        reason = _GAZE_REASONS.get(eye.get("gaze_invalid_reason"), "视线暂不可用")
        return GazeReadout(caption=reason)
    target = eye.get("gaze_target")
    if target not in ZONES:
        return GazeReadout(caption="未确定落点")
    yaw = eye.get("gaze_yaw_rel_deg")
    pitch = eye.get("gaze_pitch_rel_deg")
    # 仅细化镜面高度上的横向越界，低头看中控或副驾仍显示对应分区。
    if (target in ("off_road_other", "passenger_side")
            and yaw is not None and pitch is not None and isfinite(yaw) and isfinite(pitch)
            and abs(yaw) > zones.mirror_yaw_max_deg
            and -zones.road_pitch_up_deg <= pitch <= zones.road_pitch_down_deg):
        caption = "左后视镜外" if yaw < 0 else "右后视镜外"
        return GazeReadout(target, caption, eye.get("gaze_confidence"), outside_mirror=True)
    return GazeReadout(target, ZONES[target], eye.get("gaze_confidence"))


def number(value: Any, spec: str = ".2f", unit: str = "") -> str:
    if value is None or not isfinite(float(value)):
        return "—"
    return format(value, spec) + unit


def risk_badge(state: Mapping[str, Any]) -> tuple[str, str]:
    """展示决策模块的等级，区分当前结果、短时保留和缺测。"""
    level = state.get("risk_level")
    summary = state.get("llm_summary") or {}
    if level not in (0, 1, 2):
        return "风险待检测", "idle"
    title, tone = (("正常", "normal"), ("预警", "warning"), ("危险", "danger"))[level]
    if summary.get("quality") == "unavailable":
        if not level:
            return "风险待检测", "idle"
        return f"上次风险 {level} · {title}", tone
    return f"风险 {level} · {title}", tone


@dataclass(frozen=True)
class Event:
    timestamp: float
    label: str
    duration: float
    severe: bool = False
    basis: dict[str, Any] | None = None


class Session:
    """在推理线程逐帧合并持续事件，界面跳过旧画面也不会漏记事件。"""

    def __init__(self) -> None:
        self.owner = None
        self.locked = False
        self.events: deque[Event] = deque(maxlen=500)
        self.active: dict[str, Event] = {}
        self.count = 0
        self.ear: deque[float | None] = deque(maxlen=90)
        self.mar: deque[float | None] = deque(maxlen=90)

    def update(self, state: dict[str, Any]) -> None:
        owner = (state.get("profile") or {}).get("user_id")
        if owner != self.owner or (self.locked and state.get("driver_lock_state") == "unlocked"):
            self.events.clear()
            self.active.clear()
            self.ear.clear()
            self.mar.clear()
            self.count = 0
            self.owner = owner
        self.locked = state.get("driver_lock_state") in ("locked_known", "locked_stranger")
        eye = state.get("eye_gaze") or {}
        self.ear.append(eye.get("ear_avg"))
        self.mar.append(eye.get("mar"))
        active = {}
        # 决策事件用 type，兼容旧快照中的 label。组合风险不拆分到单个行为。
        decisions = {
            event.get("type") or event.get("label"): event
            for event in state.get("active_events") or [] if isinstance(event, Mapping)
        }
        for item in state.get("behaviors") or []:
            label = item["label"]
            duration = float(item.get("duration_sec") or 0)
            previous = self.active.get(label)
            # 仅使用上游明确给出的等级，缺省黄标表示检测事件。
            decision = decisions.get(label, {})
            basis = decision.get("decision_basis")
            basis = dict(basis) if isinstance(basis, Mapping) else None
            severe = decision.get("level", item.get("level")) in (2, 3, "high", "critical")
            if previous is None or duration < previous.duration:
                event = Event(state["timestamp"], label, duration, severe, basis)
                self.events.appendleft(event)
                self.count += 1
            else:
                event = replace(previous, duration=duration, severe=previous.severe or severe,
                                basis=previous.basis if previous.basis is not None else basis)
                if previous in self.events:
                    self.events[self.events.index(previous)] = event
            active[label] = event
        self.active = active

    def snapshot(self) -> dict[str, Any]:
        return dict(events=tuple(self.events), active=set(self.active), count=self.count,
                    ear=tuple(self.ear), mar=tuple(self.mar))
