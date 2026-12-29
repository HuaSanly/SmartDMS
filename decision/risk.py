"""融合疲劳与行为。危险级别、语音建议及精简摘要均在本地计算。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from .behavior_risk import BehaviorRisk, CONFLICTS, OBJECTS, PHONES, Risk, RiskConfig
from .config import EPS
from .statistics import number, profile_value


def _fatigue(f):
    level = f.get("fatigue_level", -1)
    if level not in (0, 1, 2, 3) or not (f.get("quality") or {}).get("data_valid", True):
        return None
    return level


def _fatigue_risk(f, level):
    reasons = set(f.get("reasons") or ())
    metrics = f.get("metrics") or {}
    basis = {"rule": "fatigue_level", "fatigue_level": level}
    thresholds = (f.get("status") or {}).get("direct_thresholds_sec") or {}
    if level == 1:
        if "sustained_closure" in reasons:
            basis.update(observation="eyes_closed", duration_sec=number(metrics.get("current_eye_closure_sec")),
                         threshold_sec=number(thresholds.get("sustained_closure")))
        return Risk("mild_fatigue", 1, 0, "A01", 6, "fatigue",
                    fresh=f.get("trigger_type") not in ("hold", "recovery"), basis=basis)
    if reasons & {"prolonged_down_closed", "down_closed"} and metrics.get("down_closed_sec"):
        rule = "prolonged_down_closed" if "prolonged_down_closed" in reasons else "down_closed"
        basis.update(observation="drowsy_nod", duration_sec=number(metrics["down_closed_sec"]),
                     threshold_sec=number(thresholds.get(rule)))
        return Risk("drowsy_nod", 2, 0, "A07", 1, "nod", basis=basis)
    if reasons & {"prolonged_closure", "extended_closure"} and metrics.get("current_eye_closure_sec"):
        rule = "prolonged_closure" if "prolonged_closure" in reasons else "extended_closure"
        basis.update(observation="eyes_closed", duration_sec=number(metrics["current_eye_closure_sec"]),
                     threshold_sec=number(thresholds.get(rule)))
        return Risk("eyes_closed", 2, 0, "A05", 1, "eyes", basis=basis)
    severe = level == 3
    code = "A03" if severe else "A01"
    if "repeated_nods" in reasons:
        code = "A08"
    elif reasons & {"repeated_extended_closures", "rapid_long_closures"}:
        code = "A06"
    elif reasons & {"critical_perclos_and_closures", "sustained_perclos"}:
        code = "A10"
    elif reasons & {"yawns_and_closures", "yawns_and_perclos"}:
        code = "A09"
    return Risk("severe_fatigue" if severe else "moderate_fatigue", 2, 0, code,
                3 if severe else 6, "severe" if severe else "fatigue", "A04" if severe else "A02",
                fresh=f.get("trigger_type") not in ("hold", "recovery"), basis=basis)


def _combine(f, level, behaviors):
    """优先保留即时闭眼/冲突，其次考虑独立风险组合，最终只挑一条语音。"""
    fatigue = _fatigue_risk(f, level) if level else None
    active = [r for r in behaviors if r.fresh]
    risks = list(behaviors)
    if fatigue:
        risks.append(fatigue)
    if not risks:
        return None
    if len(active) > 1:
        # 同一时刻有独立证据，例如进食且离路。手机相关的头姿标签已在上游合并。
        main = min(active, key=lambda r: r.priority)
        if main.kind == "distraction":
            main = next((r for r in active if r.kind in OBJECTS), main)
        risks.append(Risk(main.kind, 2, main.duration, main.voice, main.priority, main.category, main.repeat,
                          basis={"rule": "combined", "observations": [r.kind for r in active]}))
    if fatigue and active and fatigue.fresh:
        kinds = {r.kind for r in active}
        if kinds & CONFLICTS:
            r = next(r for r in active if r.kind in CONFLICTS)
            joint = Risk(r.kind, 2, r.duration, r.voice, 2, r.category, r.repeat)
        elif kinds & PHONES:
            joint = Risk("fatigue_and_phone", 2, 0, "F01", 3, "phone")
        elif "distraction" in kinds:
            joint = Risk("fatigue_and_distraction", 2, 0, "F02", 3, "distraction")
        else:
            joint = Risk("fatigue_and_behavior", 2, 0, "F03", 3, active[0].category)
        risks.insert(0, replace(joint, basis={"rule": "combined", "observations": ["fatigue", *sorted(kinds)]}))
    return min(risks, key=lambda r: (-r.level, not r.fresh, r.priority))


def _summary_behaviors(risks):
    # 一次用机同时伴随低头、视线下移，只向 LLM 报告一次用机。
    omit_gaze = any(r.kind in PHONES for r in risks)
    return [{"type": r.kind, "duration": round(r.duration, 2)} for r in risks
            if not (omit_gaze and r.kind == "distraction")]


class RiskDecision:
    """每路视频一个实例。evaluate 不做网络、文件或播放操作。"""

    def __init__(self, config: Mapping[str, Any] | None = None):
        options = dict(config or {})
        options.pop("enabled", None)
        self.cfg = RiskConfig(**options)
        self.reset()

    def reset(self):
        self.behavior = BehaviorRisk(self.cfg)
        self.level = self.last_valid = self.last_ts = self.frame_id = None
        self.user = self.driver = None
        self.recovering_since = None
        self.last_summary = self.sent_at = self._voice_status = None
        self.primary = None
        self.previous_fatigue = None

    def _session(self, state, now):
        user = profile_value(state.get("profile"), "user_id")
        driver = (state.get("behavior_observation") or {}).get("driver_id")
        frame = state.get("frame_id")
        changed = (self.last_ts is not None and now < self.last_ts
                   or frame is not None and self.frame_id is not None and frame < self.frame_id
                   or user is not None and self.user is not None and user != self.user
                   or driver is not None and self.driver is not None and driver != self.driver)
        if changed:
            self.reset()
        if user is not None:
            self.user = user
        if driver is not None:
            self.driver = driver
        if frame is not None:
            self.frame_id = frame
        if self.last_ts is not None and now - self.last_ts > self.cfg.max_gap_sec + EPS:
            self.recovering_since = None
        self.last_ts = now
        return changed

    def _update_level(self, now, candidate):
        if candidate is None:
            self.recovering_since = None
            if self.last_valid is None or now - self.last_valid + EPS >= self.cfg.missing_sec:
                self.level = None
            return
        self.last_valid = now
        if self.level is None or candidate >= self.level:
            self.level = candidate
            self.recovering_since = None
            return
        if self.recovering_since is None:
            self.recovering_since = now
        delay = self.cfg.danger_exit_sec if self.level == 2 else self.cfg.warning_exit_sec
        if now - self.recovering_since + EPS >= delay:
            self.level -= 1
            self.recovering_since = None

    def evaluate(self, state):
        now = number(state.get("timestamp"))
        if now is None:
            raise ValueError("综合风险判断需要有效秒级时间戳")
        changed = self._session(state, now)
        f = state.get("fatigue") or {}
        level = _fatigue(f)
        behaviors = self.behavior.evaluate(state, now)
        if behaviors is None:
            quality = "unavailable" if level is None else "fatigue_only"
        elif level is None:
            quality = "behavior_only"
        elif ((f.get("quality") or {}).get("detection_mode") == "partial"
              or (state.get("behavior_observation") or {}).get("unsupported_labels")):
            quality = "partial"
        else:
            quality = "full"
        risks = behaviors or []
        winner = _combine(f, level, risks)
        candidate = winner.level if winner else (None if quality == "unavailable" else 0)
        # 物体推理按 stride 抽帧。已有组合在缓存帧不重新触发单独的疲劳语音。
        defer = (winner is not None and winner.priority > 2 and self.level == 2
                 and level == self.previous_fatigue and self.primary is not None
                 and self.primary.startswith("fatigue_and_") and any(not r.fresh for r in risks))
        self.previous_fatigue = level
        self._update_level(now, candidate)
        if not self.level:
            self.primary = None
        elif not defer and winner and candidate == self.level and (winner.fresh or not self.primary):
            self.primary = winner.kind
        events = []
        if not defer and winner and winner.fresh and winner.level == self.level:
            events.append({"type": winner.kind, "level": self.level, "timestamp": now,
                           "voice_id": winner.voice if self.level == 2 else None,
                           "repeat_id": winner.repeat, "priority": winner.priority, "category": winner.category,
                           "decision_basis": winner.basis})
        reasons = f.get("reasons") or (f.get("status") or {}).get("level_reasons") or []
        summary = {
            "timestamp": now, "risk_level": self.level,
            "fatigue": {"level": level if level is not None else -1, "reasons": reasons[:3] if level else []},
            "behaviors": _summary_behaviors(risks),
            "primary_risk": self.primary, "voice": None, "quality": quality,
        }
        return {"risk_level": self.level, "active_events": events, "llm_summary": summary,
                "session_changed": changed}

    def should_send(self, summary):
        """仅标记值得推送的状态变化或持续危险，调用者决定是否发送。"""
        voice = summary.get("voice") or {}
        key = (summary["risk_level"], summary["fatigue"]["level"], summary["primary_risk"],
               summary["quality"], tuple(b["type"] for b in summary["behaviors"]))
        now = summary["timestamp"]
        changed = self.last_summary != key
        # 相邻两帧可能分别上报两条不同提醒的播放完成。
        voice_status = (voice.get("source"), voice.get("status"), voice.get("id"))
        completed = voice_status[:2] == ("local", "played") and voice_status != self._voice_status
        self._voice_status = voice_status
        due = ((changed and (self.last_summary is not None or bool(summary["risk_level"])))
               or bool(summary["risk_level"]) and (completed or self.sent_at is None
               or now - self.sent_at >= self.cfg.summary_interval_sec))
        self.last_summary = key
        if due:
            self.sent_at = now
        return due

    def close(self):
        self.reset()
