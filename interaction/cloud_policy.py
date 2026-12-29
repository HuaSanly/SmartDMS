"""The only client-facing payloads for driver questions and trip summaries."""
from collections import Counter
from dataclasses import asdict, dataclass

from utils import get_logger

from .driver_questions import question_intent

logger = get_logger(__name__)
CATEGORIES = {
    "fatigue": "疲劳", "eyes_closed": "闭眼", "yawn": "哈欠", "head_down": "低头",
    "distraction": "注意力", "phone_use": "使用手机", "smoking": "吸烟",
}
AGES = ("最近一分钟", "最近几分钟", "更早", "上次行程")
DURATIONS = ("不足10分钟", "10至30分钟", "30至60分钟", "超过60分钟")
COUNTS = ("0次", "1至2次", "3至5次", "6次及以上")
COMPLETENESS = ("观测完整", "部分观测缺失")
INTENTS = {"reminder": "解释最近提醒", "history": "介绍最近事件", "previous_reminder": "解释上次提醒"}
EVIDENCE = {"eyes_closed": "持续闭眼", "drowsy_nod": "点头", "phone_use": "使用手机"}


@dataclass(frozen=True)
class QuestionFields:
    intent: str
    category: str
    period: str
    evidence: str


@dataclass(frozen=True)
class ReportFields:
    duration: str
    reminders: str
    category: str
    coverage: str


def review_context(events, *, missing=None):
    """Project only verified event facts into the report conversation."""
    from .driver_questions import OBSERVATIONS, REVIEW_LABELS, explain_basis

    rows = []
    for event in reversed(events):
        basis = event.get("decision_basis") or {}
        row = {"事件编号": event["report_number"], "风险等级": event["level"],
               "风险类型": REVIEW_LABELS.get(event["type"], "其他风险"),
               "观测": OBSERVATIONS.get(basis.get("observation"), "未记录"),
               "依据": explain_basis(event)}
        for field, label in (("duration_sec", "观测时长秒"), ("threshold_sec", "判定门槛秒")):
            value = basis.get(field)
            row[label] = value if type(value) in (int, float) else None
        rows.append(row)
    return {"本次行程事件": rows, "观测缺失": missing if missing is not None else "缺少本人独立统计"}


def question_fields(question, facts):
    intent = question_intent(question)
    if intent not in INTENTS:
        return None
    if intent == "previous_reminder":
        event = facts["previous_warning"]
        period = "上次行程"
    else:
        events = facts["current_events"] + facts["historical_events"]
        kind = "warning" if intent == "reminder" else "detected"
        event = next((row for row in events if row["kind"] == kind), None)
        if event:
            age = event["age_sec"]
            period = AGES[0] if age <= 60 else AGES[1] if age <= 300 else AGES[2]
    if not event or event["type"] not in CATEGORIES:
        return None
    evidence = EVIDENCE.get(event.get("evidence"), "依据不足")
    return QuestionFields(INTENTS[intent], CATEGORIES[event["type"]], period, evidence)


def report_fields(duration, reminders, events, *, missing):
    bucket = DURATIONS[0] if duration < 600 else DURATIONS[1] if duration < 1800 else (
        DURATIONS[2] if duration <= 3600 else DURATIONS[3])
    count = COUNTS[0] if not reminders else COUNTS[1] if reminders <= 2 else (
        COUNTS[2] if reminders <= 5 else COUNTS[3])
    categories = Counter(CATEGORIES.get(event["type"], "其他") for event in events)
    top = categories.most_common(2)
    category = "无事件" if not top else top[0][0]
    if len(top) == 2 and top[0][1] == top[1][1]:
        category = "多类事件"
    return ReportFields(bucket, count, category, COMPLETENESS[int(missing)])


def outbound(fields):
    """Recheck the values at the transport boundary, including hand-built previews."""
    if type(fields) is QuestionFields:
        allowed = {"intent": INTENTS.values(), "category": CATEGORIES.values(),
                   "period": AGES, "evidence": (*EVIDENCE.values(), "依据不足")}
    elif type(fields) is ReportFields:
        allowed = {"duration": DURATIONS, "reminders": COUNTS,
                   "category": (*CATEGORIES.values(), "其他", "无事件", "多类事件"),
                   "coverage": COMPLETENESS}
    else:
        raise ValueError("Unsupported cloud request")
    payload = asdict(fields)
    if any(type(value) is not str or value not in allowed[key] for key, value in payload.items()):
        raise ValueError("Unsupported cloud field")
    return payload


def audit(purpose, result):
    logger.info("cloud_policy=v1 purpose=%s result=%s", purpose, result)
