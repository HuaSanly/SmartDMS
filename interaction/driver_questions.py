"""Local text questions grounded in the current driver's filtered context."""
from dataclasses import dataclass
from math import isfinite
import re

from .generation import _facts
from .reply_tone import STYLE_NAMES, format_reply, reply_tone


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
    """Correct observed ASR errors only in the corresponding question."""
    if question in ("小安我的个人基限是多少", "我的个人基限是多少", "个人基限是多少"):
        return question.replace("基限", "基线").removeprefix("小安")
    if question in ("我的个人机现事多少", "个人机现事多少"):
        return question.replace("机现事多少", "基线是多少")
    if question in ("我的语音片偏好是什么", "语音片偏好是什么"):
        return question.replace("语音片偏好", "语音偏好")
    return re.sub(r"(语音|播报)偏{2,}好", r"\1偏好", question)


def question_intent(question):
    question = "".join(question.lower().split()).strip("。，！？、,.!?")
    if question in ("疲劳", "分心", "使用手机", "低头", "打电话", "吸烟", "进食", "喝水"):
        return "review"
    if any(word in question for word in ("驾驶报告", "行程报告", "低头闭眼", "这次行程有哪些风险", "有什么问题", "有哪些风险", "哪些地方",
                                        "判断依据", "为什么这么判", "持续了多久", "有什么依据", "门槛是多少")):
        return "review"
    if question in ("确认调节", "取消调节"):
        return "control"
    if any(word in question for word in ("调到", "调成", "调高", "调低", "打开", "关闭", "恢复", "设为", "设置为")) and any(
            word in question for word in ("车窗", "座椅", "空调")):
        return "control"
    if ("眨眼" in question and "基线" not in question and "基准" not in question) or "每分钟眨" in question:
        return "current_blinks"
    if (any(word in question for word in ("缓解疲劳", "累了怎么办", "疲劳怎么办"))
            or (any(word in question for word in ("疲劳", "困", "犯困", "累"))
                and any(word in question for word in ("睡", "休息", "提神", "怎么办")))):
        return "advice"
    if re.search(r"第[一二三四五六七八九十\d]+(?:条|项|个事件|次风险)|(?:为什么|怎么|凭什么).{0,8}[一二12]级", question):
        return "review"
    if any(word in question for word in ("违规", "违章", "做错", "哪里错", "哪儿错", "哪里没做好",
                                        "哪里有问题", "为什么说我", "为什么判定我", "为什么判断我")):
        return "review"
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


REVIEW_LABELS = {
    "fatigue": "疲劳", "phone_use": "使用手机", "phone_call": "打电话", "distraction": "分心",
    "head_down": "低头", "smoking": "吸烟", "eating": "进食", "drinking": "喝水",
    "fatigue_and_phone": "疲劳和用手机", "fatigue_and_distraction": "疲劳和分心",
}
REVIEW_EVIDENCE = {
    "eyes_closed": "持续闭眼", "drowsy_nod": "低头闭眼", "phone_use": "使用手机",
    "phone_call": "打电话", "head_down": "低头", "smoking": "吸烟", "eating": "进食", "drinking": "喝水",
}

OBSERVATIONS = {**REVIEW_LABELS, **REVIEW_EVIDENCE, "head_turn": "转头",
                "gaze_off_road": "视线离开道路", "glance": "扫视仪表或后视镜",
                "driver_interference": "驾驶员受到干扰", "possible_shove": "疑似推搡",
                "possible_fight": "疑似冲突"}


def explain_basis(event):
    basis = event.get("decision_basis") or {}
    rule = basis.get("rule")
    observation = OBSERVATIONS.get(basis.get("observation"))
    duration = basis.get("duration_sec")
    limit = basis.get("threshold_sec")
    if rule == "combined":
        labels = [OBSERVATIONS.get(key) for key in basis.get("observations", ())]
        if len(labels) > 1 and all(labels):
            return f"当时同时检测到{'、'.join(labels)}，触发了组合风险规则。"
    if rule == "gaze_on_phone":
        return "当时检测到使用手机，且视线落在手机上，因此直接升为2级。"
    if rule == "gaze_diverted_to_intruder":
        return "当时检测到驾驶员受到干扰，视线转向干扰者，因此直接升为2级。"
    if rule == "immediate" and observation:
        return f"当时检测到{observation}，该行为会直接触发2级风险。"
    if rule == "repeated" and observation:
        return (f"在{basis['window_sec']:g}秒内检测到{observation}{basis['count']}次，"
                f"达到{basis['threshold_count']}次的升级门槛。")
    if observation and type(duration) in (int, float) and isfinite(duration):
        detail = (f"当时检测到{observation}，时长{duration:g}秒。" if observation.startswith("持续")
                  else f"当时检测到{observation}持续{duration:g}秒。")
        if type(limit) in (int, float) and isfinite(limit):
            relation = "未达到" if event["level"] == 1 and rule == "duration" else "达到"
            target = "2级" if rule == "duration" else "疲劳判定"
            detail += f"{relation}{target}的{limit:g}秒门槛。"
        return detail
    if rule == "fatigue_level" and basis.get("fatigue_level") in (1, 2, 3):
        return f"当时疲劳检测为{basis['fatigue_level']}级，对应综合风险{event['level']}级。"
    evidence = REVIEW_EVIDENCE.get(event.get("evidence"))
    return f"当时检测到{evidence}。" if evidence else "记录里没有更具体的触发依据。"


def review_index(question, events):
    ordinal = re.search(r"第([一二三四五六七八九十]|\d+)(?:条|项|个事件|次风险)", question)
    if ordinal:
        value = ordinal.group(1)
        return int(value) if value.isdecimal() else "一二三四五六七八九十".index(value) + 1
    matches = [i for i, event in enumerate(events) if REVIEW_LABELS.get(event["type"]) in question]
    if matches:
        return events[matches[0]].get("report_number", len(events) - matches[0])
    if len({event["type"] for event in events}) == 1:
        return events[0].get("report_number", len(events))
    return None


def explain_review(question, events, *, previous=False, selected=None, brief=False):
    """Only explain observations supported by the driver's own event records."""
    scope = "上次行程" if previous else "本次行程"
    if events is None:
        return "还没有可供复盘的本人行程记录。"
    if not events:
        return f"{scope}没有记录到驾驶风险事件。"
    number = selected if selected is not None else review_index(question, events)
    if number is None:
        labels = list(dict.fromkeys(REVIEW_LABELS.get(event["type"], "其他风险") for event in events))
        return f"{scope}记录了{'、'.join(labels)}。你想了解哪一项的判断依据？"
    event = next((item for i, item in enumerate(reversed(events), 1)
                  if item.get("report_number", i) == number), None)
    if event is None:
        return f"{scope}的本人记录中没有第{number}条风险事件。"
    label = REVIEW_LABELS.get(event["type"], "其他风险")
    basis = event.get("decision_basis") or {}
    observation = OBSERVATIONS.get(basis.get("observation"), label)
    if "报告" in question and any(word in question for word in ("看得到", "能看到", "看得见", "有没有")):
        return f"可以读取{scope}的驾驶报告。报告记录了{len(events)}条风险，最近一条是{label}。"
    if "闭眼" in question and any(word in question for word in ("没闭眼", "没有闭眼", "不是在闭眼", "没在闭眼")):
        return f"报告记录的是模型检测到的{observation}，可能有误判。需要对照原始画面才能确认。"
    if "持续了多久" in question:
        duration = basis.get("duration_sec")
        if type(duration) in (int, float) and isfinite(duration):
            return f"触发提醒时，{observation}的观测时长为{duration:g}秒。"
        return "这条记录没有保存触发时的观测时长。"
    if "门槛是多少" in question:
        limit = basis.get("threshold_sec")
        if type(limit) in (int, float) and isfinite(limit):
            return f"这次{observation}的判定门槛是{limit:g}秒。"
        if basis.get("rule") == "repeated":
            return f"升级门槛是{basis['window_sec']:g}秒内出现{basis['threshold_count']}次。"
        return "这条记录没有保存具体的判定门槛。"
    if any(word in question for word in ("哪里做错", "哪里错", "哪儿错", "哪里没做好")):
        return f"{scope}第{number}条风险是{label}，系统检测到{observation}。"
    detail = explain_basis(event)
    if brief and not any(word in question for word in ("违规", "违章", "违法")):
        return f"第{number}条{label}风险为{event['level']}级。{detail}"
    return f"{scope}第{number}条{label}风险为{event['level']}级。{detail}这是驾驶风险提示，不能据此认定交通违规。"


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
    if "空调" in question or ("车里" in question or "车内" in question) and any(
            word in question for word in ("温度", "冷暖", "暖和", "凉快")):
        value = profile.cabin_temperature_c
        return f"保存的空调目标温度是 {value:g} 摄氏度。" if value is not None else "尚未保存空调温度。"
    question = normalize_voice_question(question)
    if "语音偏好" in question or "播报偏好" in question:
        style = STYLE_NAMES.get(profile.voice_style)
        return f"你的语音偏好是{style}。" if style else "当前使用默认语音偏好。"
    return None


def answer_question(question: str, context: dict, *, upstream=None, emotion=None) -> str:
    return draft_answer(question, context, upstream=upstream, emotion=emotion).text


def driving_advice(question):
    if "睡" in question:
        return "如果是睡眠不足，睡够有帮助。开车时犯困，请先找安全地点停车休息，清醒后再出发。"
    return "如果感到疲劳，请在安全地点停车休息。"


def draft_answer(question: str, context: dict, *, upstream=None, emotion=None) -> QuestionAnswer:
    question = question.strip().lower()
    if not question or len(question) > 200:
        raise ValueError("Enter a question between 1 and 200 characters")
    facts = _facts(context)
    intent = question_intent(question)
    if intent == "control":
        answer = "目前无法调节车内设备。"
    elif intent == "advice":
        answer = driving_advice(question)
    elif intent == "current_blinks":
        eyes = context.get("current", {}).get("eyes") or {}
        rate = (eyes.get("value") or {}).get("blink_rate")
        if eyes.get("validity") == "valid" and type(rate) in (float, int) and isfinite(rate) and rate >= 0:
            answer = f"当前眨眼率为每分钟{rate:g}次。"
        else:
            answer = "当前没有有效的实时眨眼率。"
    elif intent == "review":
        events = facts["current_events"] + facts["historical_events"]
        answer = explain_review(question, [e for e in events if e["kind"] == "detected"])
    elif intent == "upstream":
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
    elif intent == "reminder":
        warnings = [event for event in facts["current_events"] + facts["historical_events"]
                    if event["kind"] == "warning"]
        if not warnings:
            answer = "本次行程没有记录到已播出的提醒。"
        else:
            event = min(warnings, key=lambda row: row["age_sec"])
            label = REVIEW_LABELS.get(event["type"], "驾驶风险")
            evidence = REVIEW_EVIDENCE.get(event["evidence"])
            answer = f"刚才播报的是{label}提醒。"
            answer += f"当时检测到{evidence}。" if evidence else "记录里没有更具体的触发依据。"
    elif intent == "history":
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
