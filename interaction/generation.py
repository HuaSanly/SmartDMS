"""Provider-neutral, offline-first reminders and observation reports."""
from dataclasses import dataclass
import json
from math import isfinite
from typing import Protocol

REMINDERS = {
    "attention": "请专注驾驶，注意前方路况。",
    "rest": "如感到疲劳，请在安全地点停车休息。",
}
REPORT_LABELS = {"observations": "当前观测", "baseline": "个人基线",
                 "recent_events": "当前场次事件摘录", "history": "历史事件摘录"}
EVENTS = {"fatigue", "distraction", "phone_use", "smoking", "eyes_closed", "yawn", "head_down", "other"}
KINDS = {"detected", "warning", "response"}
FATIGUE_EVENTS = {"fatigue", "eyes_closed", "yawn"}
SERIES = ("ear", "perclos", "yaw")


class LLMProvider(Protocol):
    def complete(self, *, instruction: str, payload: str, timeout_sec: float) -> str:
        """Return a JSON string, honoring the caller's deadline."""


@dataclass(frozen=True)
class GeneratedText:
    text: str
    source: str
    selection: str


def _category(value, choices):
    return value if isinstance(value, str) and value in choices else None


def _number(value, lower, upper):
    if type(value) in (int, float) and lower <= value <= upper and isfinite(value):
        return value
    return None


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _events(context, key):
    events = context.get(key)
    if not isinstance(events, list):
        return []
    result = []
    for entry in events[:20]:
        row = _mapping(entry)
        kind = _category(row.get("kind"), KINDS)
        age = _number(row.get("age_sec"), 0, 1e9)
        level = _number(row.get("level"), 0, 2)
        if kind and age is not None and type(level) is int:
            result.append({"kind": kind, "type": _category(row.get("event_type"), EVENTS) or "other",
                           "evidence": _category(row.get("evidence"), {"eyes_closed", "drowsy_nod", "phone_use"}),
                           "level": level, "age_sec": age})
    return result


def _facts(context):
    """Project Context v1 onto local question and report facts."""
    if type(context.get("schema_version")) is not int or context["schema_version"] != 1:
        raise ValueError("Expected Context Builder schema v1")
    source = _category(context.get("provenance"), {"synthetic", "perception"})
    if not source:
        raise ValueError("Unknown context provenance")
    current = _mapping(context.get("current"))
    fatigue = _mapping(current.get("fatigue"))
    eyes = _mapping(current.get("eyes"))
    current_ear = _number(_mapping(eyes.get("value")).get("ear"), 0, 2) if eyes.get("validity") == "valid" else None
    fatigued = _mapping(fatigue.get("value")).get("fatigued") if fatigue.get("validity") == "valid" else None
    baseline = _mapping(_mapping(context.get("baseline")).get("values"))
    recent = _mapping(context.get("recent"))
    trends = {}
    for key in SERIES:
        value = _mapping(recent.get(key))
        n = _number(value.get("n"), 0, 100000)
        trends[key] = {"n": n if type(n) is int else None,
                       "median": _number(value.get("median"), -180, 180) if n else None,
                       "delta": _number(value.get("last_minus_first"), -360, 360) if n and n >= 2 else None}
    previous = _mapping(context.get("previous_trip"))
    warning = _mapping(previous.get("warning"))
    previous_warning = None
    if warning:
        previous_warning = {"type": _category(warning.get("type"), EVENTS) or "other",
                            "evidence": _category(warning.get("evidence"), {"eyes_closed", "drowsy_nod", "phone_use"})}
    risk = context.get("risk_level")
    return {"provenance": source, "current_ear": current_ear,
            "has_previous_trip": bool(previous), "previous_warning": previous_warning,
            "upstream_risk": risk if type(risk) is int and risk in (0, 1, 2) else None,
            "fatigued": fatigued if type(fatigued) is bool else None,
            "ear_baseline": _number(baseline.get("ear_base"), 0, 2),
            "recent": trends, "current_events": _events(context, "current_events"),
            "historical_events": _events(context, "historical_events")}


class InteractionText:
    """Use a provider only to choose among locally supported outputs."""

    def __init__(self, provider: LLMProvider | None = None, *, timeout_sec: float = 3,
                 allow_perception_provider: bool = False):
        if _number(timeout_sec, .05, 30) is None:
            raise ValueError("Provider timeout must be within 0.05–30 seconds")
        self.provider = provider
        self.timeout_sec = timeout_sec
        self.allow_perception_provider = allow_perception_provider

    def _choose(self, task, facts, allowed, default):
        if self.provider is None or (facts["provenance"] == "perception" and not self.allow_perception_provider):
            return default, "local"
        request = json.dumps({"task": task, "allowed": sorted(allowed), "context": facts},
                             ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        try:
            answer = self.provider.complete(
                instruction='Choose one supported option. Return only JSON {"selection":"option"}.',
                payload=request, timeout_sec=self.timeout_sec,
            )
            if not isinstance(answer, str) or len(answer) > 256:
                return default, "fallback"
            parsed = json.loads(answer)
            selection = _category(_mapping(parsed).get("selection"), allowed)
            if not selection or set(parsed) != {"selection"}:
                return default, "fallback"
            return selection, "provider_selection"
        except Exception:
            # Suppress provider errors here; they can contain request data or credentials.
            return default, "fallback"

    def reminder(self, context):
        facts = _facts(context)
        supports_rest = facts["fatigued"] is True or any(
            row["type"] in FATIGUE_EVENTS and row["age_sec"] <= 10 and row["kind"] in {"detected", "warning"}
            for row in facts["current_events"])
        available = {"attention", "rest"} if supports_rest else {"attention"}
        default = "rest" if supports_rest else "attention"
        selection, source = self._choose("reminder", facts, available, default)
        return GeneratedText(REMINDERS[selection], source, selection)

    def report(self, context):
        facts = _facts(context)
        ear, base = facts["current_ear"], facts["ear_baseline"]
        n = facts["recent"]["ear"]["n"]
        sections = {
            "observations": (f"当前 EAR {ear:.3f}。 " if ear is not None else "当前 EAR 缺测。 ")
            + (f"近期有效 EAR 样本 {n} 个。" if n is not None else "近期 EAR 样本数未知。")
        }
        delta = facts["recent"]["ear"]["delta"]
        if delta is not None:
            sections["observations"] += f" 窗口内 EAR 首尾差 {delta:+.3f}。"
        if base is not None:
            sections["baseline"] = f"个人 EAR 基线 {base:.3f}。"
        for section, key in (("recent_events", "current_events"), ("history", "historical_events")):
            if facts[key]:
                kinds = [entry["kind"] for entry in facts[key]]
                sections[section] = (f"上下文提供 {len(kinds)} 条记录，检测 {kinds.count('detected')} 条，"
                                     f"提醒 {kinds.count('warning')} 条，观察响应 {kinds.count('response')} 条。")
        chosen, source = self._choose("report_emphasis", facts, set(sections), "observations")
        order = (chosen, *(k for k in sections if k != chosen))
        header = "合成回放报告" if facts["provenance"] == "synthetic" else "驾驶观测摘要"
        lines = [header] + [f"{REPORT_LABELS[k]}  {sections[k]}" for k in order]
        return GeneratedText("\n".join(lines), source, chosen)
