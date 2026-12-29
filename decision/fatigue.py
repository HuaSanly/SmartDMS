"""单驾驶员、单视频流的疲劳判断。只消费感知结果，不产生风险级别或告警。"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from typing import Any

from .config import BEHAVIOR, EPS, MINUTE, FatigueConfig
from .statistics import BehaviorCounts, EyeWindow, History, eye_sample, number, profile_value

LABELS = {-1: "unknown", 0: "normal", 1: "mild", 2: "moderate", 3: "severe"}


def _points(value, points, thresholds=None):
    if value is None:
        return None
    index = min(value, len(points)) if thresholds is None else bisect_right(thresholds, value + EPS)
    return points[index - 1] if index else 0


class _Rules:
    """各个持续条件独立计时，直接判定与评分并行。"""

    def __init__(self, cfg: FatigueConfig):
        self.cfg = cfg
        self.since: dict[str, float] = {}

    def _held(self, key, now, condition, seconds):
        if not condition:
            self.since.pop(key, None)
            return False
        return now - self.since.setdefault(key, now) + EPS >= seconds

    def score(self, now, m, perclos, blink_base):
        cfg = self.cfg
        rate = m["blink_rate"]
        deviation = None if rate is None or not blink_base else abs(rate / blink_base - 1)
        abnormal = self._held("blink", now, deviation is not None and deviation + EPS >= cfg.blink_deviation[0],
                              cfg.blink_hold_sec)
        points = {
            "eye_closure_score": _points(m["max_eye_closure_sec_10s"], cfg.closure_points, cfg.closure_sec),
            "perclos_score": _points(perclos, cfg.perclos_points, cfg.perclos_ratios),
            "long_closure_score": _points(m["long_closure_count_60s"], cfg.long_closure_points),
            "head_nod_score": _points(m["drowsy_nod_count_60s"], cfg.nod_points),
            "yawn_score": _points(m["yawn_count_180s"], cfg.yawn_points),
            "eye_rubbing_score": _points(m["eye_rubbing_count_180s"], cfg.rubbing_points),
        }
        if m["current_eye_closure_sec"] is None:
            return dict.fromkeys((*points, "blink_score", "total_score"))
        eye = points["eye_closure_score"] + (points["perclos_score"] or 0) + points["long_closure_score"]
        blink = _points(deviation, cfg.blink_points, cfg.blink_deviation)
        points["blink_score"] = blink if blink is None or (abnormal and eye) else 0
        head = points["head_nod_score"] or 0
        other = (points["yawn_score"] or 0) + (points["eye_rubbing_score"] or 0) + (points["blink_score"] or 0)
        points["total_score"] = sum(min(v, cap) for v, cap in zip((eye, head, other), cfg.group_caps))
        return points

    def direct(self, now, m, perclos):
        cfg = self.cfg
        current = m["current_eye_closure_sec"] + EPS
        overlap = (m["down_closed_sec"] or 0) + EPS
        _, _, mild, moderate, severe = cfg.closure_sec
        p = 0.0 if perclos is None else perclos + EPS
        _, elevated, _, high, critical = cfg.perclos_ratios
        sustained = self._held("high", now, p >= high, cfg.perclos_hold_sec[0])
        extreme = self._held("critical", now, p >= critical, cfg.perclos_hold_sec[1])
        yawns = (m["yawn_count_180s"] or 0) >= cfg.frequent_yawns
        repeated = m["mild_closure_count_60s"]
        rules = (
            (3, "prolonged_closure", current >= severe),
            (3, "prolonged_down_closed", overlap >= moderate),
            (3, "rapid_long_closures", m["moderate_closure_count_10s"] >= cfg.paired_count),
            (3, "repeated_nods", (m["drowsy_nod_count_60s"] or 0) >= cfg.frequent_nods),
            (3, "critical_perclos_and_closures", extreme and repeated >= cfg.paired_count),
            (2, "extended_closure", current >= moderate),
            (2, "down_closed", overlap >= mild),
            (2, "sustained_perclos", sustained),
            (2, "repeated_extended_closures", repeated >= cfg.repeat_count),
            (2, "yawns_and_closures", yawns and repeated >= cfg.paired_count),
            (1, "sustained_closure", current >= mild),
            (1, "repeated_closures", m["long_closure_count_60s"] >= cfg.repeat_count),
            (1, "yawns_and_perclos", yawns and p >= elevated),
        )
        level = max((level for level, _, hit in rules if hit), default=0)
        return level, [reason for severity, reason, hit in rules if hit and severity == level]


class _Level:
    """评分逐档计时，直接规则可跨级提升，恢复只能逐级进行。"""

    def __init__(self, cfg: FatigueConfig):
        self.cfg = cfg
        self.level = -1
        self.last_valid = -1
        self.last_seen: float | None = None
        self.since: float | None = None
        self.up: dict[int, float] = {}
        self.recovery = 0.0
        self.recovering = False
        self.reasons: list[str] = []

    def update(self, now, dt, score, direct, reasons, ready, interruption, covered):
        cfg = self.cfg
        if dt is None or not ready:
            self.up.clear()
            self.recovering = False
        # 无效帧和断帧合并计时，首个恢复观测的帧也要检查超时。
        expired = self.last_seen is None or now - self.last_seen + EPS >= cfg.hold_sec
        if expired:
            self.recovery = 0.0
            self.recovering = False
        previous = self.level
        if not ready and not direct:
            # 冷启动时已触发的直接规则保留到评分可用。仍需连续看到双眼。
            if covered and self.level > 0 and dt is not None:
                self.last_seen = now
            elif expired:
                self.level = -1
            return -1, "unavailable" if self.level < 0 else "hold"

        self.last_seen = now
        raw = bisect_right(cfg.enter_scores, score) if ready else -1
        candidate = max(raw, direct) if direct else raw
        if self.level < 0 and self.last_valid > 0:
            # 同一驾驶员重新可见时，丢失期间不能作为疲劳恢复的证据。
            self.level = self.last_valid
        target = direct
        for i, seconds in enumerate(cfg.enter_sec, 1):
            if raw < i:
                self.up.pop(i, None)
            elif now - self.up.setdefault(i, now) + EPS >= seconds:
                target = max(target, i)

        trigger = "hold"
        if target >= self.level:
            self.level = target
            trigger = "rule" if direct and target == direct else "score"
            self.reasons = reasons.copy()
            self.recovery = 0.0
            self.recovering = False
        elif ready and self.level > 0:
            i = self.level - 1
            if not interruption and score < cfg.exit_scores[i] and direct < self.level:
                if self.recovering:
                    self.recovery += dt
                self.recovering = True
                if self.recovery + EPS >= cfg.exit_sec[i]:
                    self.level -= 1
                    self.recovery = 0.0
                    self.recovering = False
                    trigger = "recovery"
                    self.reasons = ["gradual_recovery"]
            else:
                self.recovering = False
                self.recovery = 0.0
        self.last_valid = self.level
        if self.level != previous:
            self.since = now
        return candidate, trigger


class FatigueDetector:
    """每个会话持有一个实例，evaluate 接收 pipeline 单帧 state，返回 fatigue 字典。"""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.cfg = FatigueConfig(**dict(config or {}))
        self.reset()

    def reset(self) -> None:
        self._start = self._last = self._frame_id = None
        self._user = self._driver = None
        self._eyes = EyeWindow(self.cfg)
        self._behaviors = BehaviorCounts()
        self._history = History()
        self._rules = _Rules(self.cfg)
        self._level = _Level(self.cfg)

    def _session(self, state, now):
        user = profile_value(state.get("profile"), "user_id")
        driver = (state.get("behavior_observation") or {}).get("driver_id")
        frame_id = state.get("frame_id")
        if (self._last is not None and now < self._last
                or frame_id is not None and self._frame_id is not None and frame_id < self._frame_id
                or user is not None and self._user is not None and user != self._user
                or driver is not None and self._driver is not None and driver != self._driver):
            self.reset()
        if user is not None:
            self._user = user
        if driver is not None:
            self._driver = driver
        if frame_id is not None:
            self._frame_id = frame_id
        dt = now - self._last if self._last is not None else 0.0
        self._last = now
        return dt if dt <= self.cfg.max_gap_sec + EPS else None

    def evaluate(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """timestamp 是有限秒数。输入只读，未观测到的指标和分数为 None。"""
        now = number(state.get("timestamp"))
        if now is None:
            raise ValueError("fatigue 需要有限的帧时间戳 timestamp（秒）")
        cfg = self.cfg
        dt = self._session(state, now)
        closed, pitch = eye_sample(state, cfg)
        observed, metrics = self._eyes.update(now, closed, pitch)
        counts, missing = self._behaviors.update(now, state)
        rate = number((state.get("eye_gaze") or {}).get("blink_rate"))
        base = number(profile_value(state.get("profile"), "blink_rate_base"))
        if base is None or base <= 0:
            base = cfg.blink_rate_base
        metrics.update(yawn_count_180s=counts["yawning"], eye_rubbing_count_180s=counts["eye_rubbing"],
                       blink_rate=rate if rate is not None and rate >= 0 and closed is not None else None)
        if self._start is None and closed is not None:
            self._start = now
        elapsed = now - self._start if self._start is not None else 0.0
        coverage = observed / min(elapsed, MINUTE) if elapsed else 0.0
        covered = closed is not None and coverage + EPS >= cfg.min_coverage
        ready = covered and observed + EPS >= cfg.min_valid_sec
        perclos_ready = ready and observed + EPS >= cfg.perclos_min_sec
        perclos = metrics["perclos_60s"] if perclos_ready else None

        if pitch is None:
            missing.append("head_pitch")
        if closed is None:
            missing.append("eyes_closed")
        mode = "unavailable" if closed is None else ("partial" if missing else "full")
        if not perclos_ready:
            missing.append("perclos_60s")
        if metrics["blink_rate"] is None or base is None:
            missing.append("blink_score")

        if dt is None or closed is None:
            self._rules.since.clear()
        previous = self._level.level
        reasons = []
        scores = self._rules.score(now, metrics, perclos, base)
        direct = 0
        if closed is not None:
            direct, reasons = self._rules.direct(now, metrics, perclos)
            reasons.extend(name.removesuffix("_score") for name, value in scores.items()
                           if name != "total_score" and value)
        score = scores["total_score"]
        interruption = ((metrics["current_eye_closure_sec"] or 0) + EPS >= cfg.closure_sec[1]
                        or bool(self._eyes.nods and self._eyes.nods[-1] == now))
        candidate, trigger = self._level.update(now, dt, score, direct, reasons, ready, interruption, covered)
        level = self._level.level
        status = self._history.update(now, level, score if candidate >= 0 else None, dt is not None)
        status.update(previous_level=previous, level_changed=level != previous,
                      state_duration_sec=round(now - self._level.since, 3) if level >= 0 else None,
                      recovery_sec=round(self._level.recovery, 3), direct_level=direct if closed is not None else None,
                      level_reasons=list(self._level.reasons) if level > 0 else [])
        thresholds = {"sustained_closure": cfg.closure_sec[2], "extended_closure": cfg.closure_sec[3],
                      "prolonged_closure": cfg.closure_sec[4], "down_closed": cfg.closure_sec[2],
                      "prolonged_down_closed": cfg.closure_sec[3]}
        status["direct_thresholds_sec"] = {r: thresholds[r] for r in reasons if r in thresholds}
        return {
            "is_fatigued": level > 0 if level >= 0 else None,
            "fatigue_level": level, "fatigue_label": LABELS[level], "fatigue_score": score,
            "candidate_level": candidate, "trigger_type": trigger, "reasons": reasons,
            "metrics": {k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            "scores": scores, "status": status,
            "quality": {
                "data_valid": candidate >= 0, "detection_mode": mode,
                "is_warming_up": elapsed < BEHAVIOR, "perclos_ready": perclos_ready,
                "valid_observation_sec": round(observed, 6), "observation_ratio": round(coverage, 6),
                "unavailable_metrics": missing, "last_valid_level": self._level.last_valid,
            },
        }

    def close(self) -> None:
        self.reset()
