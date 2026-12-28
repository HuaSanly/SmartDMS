"""Local text questions grounded in the current driver's filtered context."""
from dataclasses import dataclass
import re

from .generation import _facts
from .reply_tone import format_reply, reply_tone


ROAD = {"clear": "路况畅通", "congestion": "前方拥堵", "reduced_visibility": "能见度较低"}
NAVIGATION = {"keep_lane": "建议保持当前车道", "service_area_ahead": "前方有服务区"}

INTENT_PHRASES = {
    "previous_reminder": ("我上次开车为什么被提醒", "上一次的提醒", "上次行程有什么提醒", "上一程为什么提醒我"),
    "reminder": ("为什么提醒", "刚才为什么提醒", "为什么发出警报", "刚才是什么提醒",
                 "你为什么提醒我", "刚才那个警报是怎么回事", "我刚才为什么收到提醒"),
    "history": ("最近有什么事件", "查看驾驶历史", "最近的驾驶历史", "我之前开车有什么问题",
                "我最近开车怎么样", "我今天开车表现怎么样", "我上次开车有什么提醒", "最近有没有异常"),
    "baseline": ("我的驾驶基线", "我的个人基线", "我的眼睛基线是多少", "我的基线是多少",
                 "我的个人参数是什么"),
    "upstream": ("上游有什么提示", "当前有什么提示", "前方路况如何", "前面路况怎么样",
                 "前面有服务区吗", "现在有什么导航提示", "前方有什么情况"),
    "status": ("当前风险状态", "现在的风险状态", "我现在状态怎么样", "现在安全吗", "我的眼部状态",
               "我现在累不累", "我现在开车安全吗", "现在有什么风险", "我现在疲劳吗"),
}
QUESTIONS = tuple(phrase for phrases in INTENT_PHRASES.values() for phrase in phrases)
EXACT_INTENTS = {phrase: intent for intent, phrases in INTENT_PHRASES.items() for phrase in phrases}


def normalize_voice_question(question):
    """Limit repeated-token correction to the observed preference phrase."""
    return re.sub(r"(语音|播报)偏{2,}好", r"\1偏好", question)


def question_intent(question):
    question = "".join(question.lower().split()).strip("。，！？、,.!?")
    # The local Chinese recognizer sometimes transcribes 基线 as 机械 in this question.
    if question.endswith(("个人机械是多少", "个人机械是什么")):
        return "baseline"
    if any(word in question for word in ("上次", "上一次", "上一程", "上一趟", "上一段行程")) and any(
        word in question for word in ("提醒", "警报", "预警", "报警")
    ):
        return "previous_reminder"
    if question in EXACT_INTENTS:
        return EXACT_INTENTS[question]
    cues = {
        "baseline": ("基线", "个人机线", "眼睛机线", "个人参数", "baseline"),
        "reminder": ("警报", "预警", "为什么提醒", "提醒我", "收到提醒"),
        "upstream": ("上游", "路况", "导航", "服务区", "前方", "前面"),
        "history": ("事件", "历史", "之前开车", "上次开车", "最近开车", "开车表现", "异常", "history", "event"),
        "status": ("状态", "风险", "疲劳", "累不累", "安全", "ear", "status", "risk", "fatigue"),
    }
    return next((intent for intent, words in cues.items() if any(word in question for word in words)), None)


@dataclass(frozen=True)
class QuestionAnswer:
    text: str
    tone: str


def profile_answer(question, profile, context):
    """Preferences stay local even when the driver has enabled cloud Q&A."""
    if not profile:
        return None
    if "眨眼" in question and any(word in question for word in ("基线", "频率", "眨眼率")):
        value = ((context.get("baseline") or {}).get("values") or {}).get("blink_rate_base")
        return f"你的眨眼率基线是每分钟 {value:g} 次。" if value is not None else "当前没有个人眨眼率基线。"
    if "座椅" in question:
        value = profile.seat_position_pct
        return f"保存的座椅前后位置是百分之 {value:g}。" if value is not None else "尚未保存座椅位置。"
    if "空调" in question:
        value = profile.cabin_temperature_c
        return f"保存的空调目标温度是 {value:g} 摄氏度。" if value is not None else "尚未保存空调温度。"
    question = normalize_voice_question(question)
    if "语音偏好" in question or "播报偏好" in question:
        style = {"calm": "平和", "warm": "轻快", "reassuring": "安抚", "supportive": "温和"}.get(profile.voice_style)
        return f"你的语音偏好是{style}。" if style else "当前使用默认语音偏好。"
    return None


def answer_question(question: str, context: dict, *, upstream=None, emotion=None) -> str:
    return draft_answer(question, context, upstream=upstream, emotion=emotion).text


def draft_answer(question: str, context: dict, *, upstream=None, emotion=None) -> QuestionAnswer:
    question = question.strip().lower()
    if not question or len(question) > 200:
        raise ValueError("Enter a question between 1 and 200 characters")
    facts = _facts(context)
    intent = question_intent(question)
    if intent == "upstream":
        upstream = upstream or {}
        notes = [labels.get(value) for value, labels in (
            (upstream.get("road_condition"), ROAD), (upstream.get("navigation_hint"), NAVIGATION)
        ) if isinstance(value, str)]
        answer = "上游提供的信息为：" + "，".join(filter(None, notes)) + "。" if any(notes) else "当前没有可用的上游路况或导航信息。"
    elif intent == "baseline":
        baseline = facts["ear_baseline"]
        answer = f"当前个人 EAR 基线为 {baseline:.3f}。" if baseline is not None else "当前没有可用的个人 EAR 基线。"
    elif intent == "previous_reminder" or (
        intent == "history" and not facts["current_events"] and not facts["historical_events"]
        and facts["has_previous_trip"]
    ):
        warning = facts["previous_warning"]
        if context.get("identity") != "verified":
            answer = "当前尚未确认驾驶员身份。"
        elif not facts["has_previous_trip"]:
            answer = "还没有你的已结束行程记录。"
        elif warning is None:
            answer = "上次行程没有记录到已播出的提醒。"
        else:
            categories = {"fatigue": "疲劳", "distraction": "注意力", "phone_use": "使用手机",
                          "smoking": "吸烟", "eyes_closed": "闭眼", "head_down": "低头", "yawn": "哈欠"}
            category = categories.get(warning["type"], "其他")
            evidence = {"eyes_closed": "持续闭眼", "drowsy_nod": "点头", "phone_use": "使用手机"}
            reason = evidence.get(warning["evidence"])
            answer = f"上次行程最后一次播报的是{category}提醒。"
            answer += f"记录的依据是{reason}。" if reason else "现有记录不足以确认具体触发原因。"
    elif intent in ("reminder", "history"):
        current = facts["current_events"]
        history = facts["historical_events"]
        labels = {"fatigue": "疲劳", "distraction": "分心", "eyes_closed": "闭眼", "yawn": "哈欠",
                  "phone_use": "使用手机", "smoking": "吸烟", "head_down": "低头"}
        relevant = {"detected": "检测到", "warning": "交接了关于"}
        latest = next((row for row in current if row["kind"] in relevant), None)
        scope = "当前片段"
        if latest is None:
            latest = next((row for row in history if row["kind"] in relevant), None)
            scope = "历史片段"
        if latest:
            label = labels.get(latest["type"], "其他事件")
            action = f"交接了{label}提醒" if latest["kind"] == "warning" else f"检测到{label}事件"
            recent = f"{scope}最近{action}，等级 {latest['level']}。"
        else:
            recent = "当前与历史片段的摘要中没有检测事件或提醒。"
        answer = f"{recent} 当前与以往身份片段的事件摘录分别有 {len(current)} 条和 {len(history)} 条。"
    elif intent == "status":
        risk, ear = facts["upstream_risk"], facts["current_ear"]
        risk_label = {0: "正常", 1: "一级预警", 2: "二级干预"}.get(risk, "未知")
        ear_label = f"{ear:.3f}" if ear is not None else "缺测"
        answer = f"上游风险状态为{risk_label}。当前 EAR 为 {ear_label}。"
    else:
        answer = "没听懂，请再说一遍。"
    tone = reply_tone(question, emotion=emotion, risk_level=facts["upstream_risk"])
    return QuestionAnswer(format_reply(answer, tone, facts["provenance"]), tone)
