"""将同一行为的头姿、视线和物体证据合并成独立风险。"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, fields, replace
from math import isfinite

from .config import EPS
from .statistics import number

GLANCES = {"left_mirror", "right_mirror", "rearview_mirror", "instrument_cluster"}
SIDE = {"look_left", "look_right", "head_turn_left", "head_turn_right"}
GAZE = {"gaze_down", "gaze_off_road"}
ATTENTION = SIDE | {"head_down"} | GAZE
OBJECTS = {"drinking": "D03", "eating": "D04", "smoking": "D01"}
CONFLICTS = {"possible_fight", "possible_shove", "driver_interference"}
PHONES = {"phone_use", "phone_call"}


@dataclass(frozen=True)
class RiskConfig:
    phone_sec: float = 1.5
    object_sec: float = 3
    interference_sec: float = 1
    gaze_sec: float = 2
    glance_sec: float = 3
    head_down_sec: float = 2.5
    head_side_sec: float = 3
    repeat_min_gaze_sec: float = 1
    repeat_window_sec: float = 60
    repeat_count: int = 3
    intrusion_window_sec: float = 30
    intrusion_count: int = 2
    danger_exit_sec: float = 5
    warning_exit_sec: float = 10
    missing_sec: float = 2
    max_gap_sec: float = 0.5
    summary_interval_sec: float = 30

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if (isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value)
                    or value <= 0 or field.name.endswith("_count") and not isinstance(value, int)):
                raise ValueError(f"decision.risk.{field.name} 参数无效")


@dataclass(frozen=True)
class Risk:
    kind: str
    level: int
    duration: float
    voice: str
    priority: int
    category: str
    repeat: str | None = None
    fresh: bool = True
    basis: dict | None = None


class BehaviorRisk:
    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self.history = defaultdict(deque)
        self.active = set()
        self.attention_sources = set()
        self.last_objects = {}

    def _repeated(self, kind, now, eligible, current):
        intrusion = kind == "driver_interference"
        window = self.cfg.intrusion_window_sec if intrusion else self.cfg.repeat_window_sec
        threshold = self.cfg.intrusion_count if intrusion else self.cfg.repeat_count
        times = self.history[kind]
        while times and times[0] <= now - window + EPS:
            times.popleft()
        if eligible:
            current.add(kind)
            if kind not in self.active:
                times.append(now)
        return eligible and len(times) >= threshold

    def _attention(self, state, labels, now, current):
        cfg = self.cfg
        eye = state.get("eye_gaze") or {}
        obs = state.get("behavior_observation") or {}
        orientation = obs.get("orientation") or {}
        # 回放只含已确认标签时仍接受视线事件。上游显式标为无效时只看头姿。
        confirmed = "gaze_down" in labels or "gaze_off_road" in labels
        valid = eye.get("gaze_valid", orientation.get("gaze_valid", confirmed))
        zone = eye.get("gaze_target") or orientation.get("gaze_zone", "unknown")
        if (eye.get("eyes_closed") is True or (obs.get("face_actions") or {}).get("eyes_closed") is True
                or valid and zone == "road_ahead"):
            return None
        glance = valid and zone in GLANCES
        if glance:
            # 合理扫视必须等上游 gaze_off_road 确认，不能用兼容的 look_* 提前触发。
            duration = labels.get("gaze_off_road")
            limit = cfg.glance_sec
            code = "C04" if zone == "instrument_cluster" else "C03"
        elif valid:
            values = [labels[k] for k in ("gaze_down", "gaze_off_road") if k in labels]
            duration = max(values, default=None)
            limit = cfg.gaze_sec
            code = ("C04" if zone == "center_console" else "C02" if "gaze_down" in labels
                    else "C03" if zone == "passenger_side" or SIDE.intersection(labels) else "C01")
        elif "head_down" in labels:
            duration, limit, code = labels["head_down"], cfg.head_down_sec, "C02"
        else:
            duration = max((labels[k] for k in SIDE if k in labels), default=None)
            limit, code = cfg.head_side_sec, "C03"
        if duration is None:
            return None
        repeated = self._repeated("distraction", now, not glance and duration + EPS >= cfg.repeat_min_gaze_sec, current)
        if "distraction" in current:
            self.attention_sources = labels.keys() & (GAZE if valid else ATTENTION - GAZE)
        level = 2 if repeated or duration + EPS >= limit else 1
        if glance:
            observation = "glance"
        elif valid:
            observation = "gaze_off_road"
        else:
            observation = "head_down" if "head_down" in labels else "head_turn"
        basis = self._behavior_basis("distraction", observation, duration, limit, repeated)
        return Risk("distraction", level, duration, "C05" if repeated else code, 5, "distraction", basis=basis)

    def _behavior_basis(self, kind, observation, duration, limit, repeated):
        basis = {"observation": observation, "duration_sec": duration}
        if repeated:
            intrusion = kind == "driver_interference"
            basis.update(rule="repeated", count=len(self.history[kind]),
                         threshold_count=self.cfg.intrusion_count if intrusion else self.cfg.repeat_count,
                         window_sec=self.cfg.intrusion_window_sec if intrusion else self.cfg.repeat_window_sec)
        else:
            basis.update(rule="duration", threshold_sec=limit)
        return basis

    def _objects(self, labels, reasons, now, current):
        risks = {}
        for kind in sorted(labels.keys() & OBJECTS.keys()):
            repeated = self._repeated(kind, now, True, current)
            level = 2 if repeated or labels[kind] + EPS >= self.cfg.object_sec else 1
            code = "D05" if repeated else OBJECTS[kind]
            risks[kind] = Risk(kind, level, labels[kind], code, 7, kind, "D02" if code == "D01" else None,
                               basis=self._behavior_basis(kind, kind, labels[kind], self.cfg.object_sec, repeated))
        if "phone_call" in labels:
            risks["phone_call"] = Risk("phone_call", 2, labels["phone_call"], "B04", 4, "call", "B05",
                                       basis={"rule": "immediate", "observation": "phone_call"})
        elif "phone_use" in labels:
            aligned = "gaze_on_phone" in reasons.get("phone_use", ())
            danger = aligned or labels["phone_use"] + EPS >= self.cfg.phone_sec
            basis = ({"rule": "gaze_on_phone", "observation": "phone_use", "duration_sec": labels["phone_use"]}
                     if aligned else self._behavior_basis("phone_use", "phone_use", labels["phone_use"],
                                                          self.cfg.phone_sec, False))
            risks["phone_use"] = Risk("phone_use", 2 if danger else 1, labels["phone_use"],
                                      "B03" if aligned else "B01", 4, "phone", "B02", basis=basis)
        for kind in ("possible_fight", "possible_shove", "driver_interference"):
            if kind not in labels:
                continue
            if kind == "driver_interference":
                repeated = self._repeated(kind, now, True, current)
                danger = (repeated or labels[kind] + EPS >= self.cfg.interference_sec
                          or "gaze_diverted_to_intruder" in reasons.get(kind, ()))
                basis = self._behavior_basis(kind, kind, labels[kind], self.cfg.interference_sec, repeated)
                if "gaze_diverted_to_intruder" in reasons.get(kind, ()):
                    basis = {"rule": "gaze_diverted_to_intruder", "observation": kind}
                risks[kind] = Risk(kind, 2 if danger else 1, labels[kind], "E01", 2, "interference", "E02", basis=basis)
            else:
                risks[kind] = Risk(kind, 2, labels[kind], "E03", 2, "conflict",
                                   basis={"rule": "immediate", "observation": kind})
            break
        return risks

    def evaluate(self, state, now):
        obs = state.get("behavior_observation") or {}
        events = state.get("behaviors")
        if (events is None or obs.get("state", "observed") != "observed"
                or obs.get("driver_visible") is False or obs.get("driver_lock") in ("lost", "searching")):
            self.last_objects.clear()
            return None
        held = set(obs.get("held_labels") or ())
        unsupported = set(obs.get("unsupported_labels") or ())
        observed = obs.get("observed_labels")
        labels = {}
        for item in events:
            key = item.get("label")
            duration = number(item.get("duration_sec", 0))
            if (key in held or key in unsupported or duration is None or duration < 0
                    or observed is not None and key not in observed):
                continue
            labels[key] = max(labels.get(key, 0), duration)

        current = set()
        gaze = self._attention(state, labels, now, current)
        if obs.get("cached"):
            # 抽帧只复用已见物体，不能用缓存证据构成新的组合。头姿及视线仍逐帧更新。
            objects = [replace(r, fresh=False) for k, r in self.last_objects.items() if k in labels]
            current.update(self.active - {"distraction"})
        else:
            self.last_objects = self._objects(labels, obs.get("reasons") or {}, now, current)
            objects = list(self.last_objects.values())
        if held.intersection(ATTENTION):
            held.add("distraction")
        # 局部缺测只保留去重状态，不将旧事件作为本帧风险。分心按上次的实际来源判断。
        for kind in self.active:
            sources = self.attention_sources if kind == "distraction" else {kind}
            usable = sources - unsupported
            if not usable or (observed is not None and usable.isdisjoint(observed)):
                held.add(kind)
        self.active = current | (self.active & held)
        # 手机与头眼偏移常来自同一个动作。离路本身严重时仍保留它供判断。
        if gaze and gaze.level == 1 and any(r.kind in PHONES for r in objects):
            gaze = None
        return objects + ([gaze] if gaze else [])
