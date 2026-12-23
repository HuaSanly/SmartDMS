"""Choose answer wording from an explicit emotion or a textual self-report."""
import re


EMOTION_TONES = {
    "neutral": "neutral",
    "anxious": "reassuring",
    "frustrated": "calm",
    "sad": "supportive",
    "happy": "warm",
}
TONE_OPENINGS = {
    "reassuring": "我先说清楚目前能确认的情况。",
    "calm": "我来把这件事解释清楚。",
    "supportive": "我会陪你一起看看已有的信息。",
    "warm": "好呀，我们一起看看。",
}
TONE_INSTRUCTIONS = {
    "reassuring": "正文语气平缓，先说明能确认的事实，再说明缺失的信息。避免保证安全。",
    "calm": "正文直接、平和，先回答问题，再简短解释依据。避免争辩或责备。",
    "supportive": "正文温和、简洁，用词避免评价驾驶员。不要推断情绪或健康状况。",
    "warm": "正文自然友好，保留必要的事实和不确定性。避免夸张赞扬。",
}
SELF_REPORTED_EMOTIONS = {
    "紧张": "anxious", "担心": "anxious", "焦虑": "anxious", "害怕": "anxious", "慌": "anxious",
    "烦": "frustrated", "烦躁": "frustrated", "生气": "frustrated", "着急": "frustrated",
    "难过": "sad", "沮丧": "sad", "失落": "sad",
    "开心": "happy", "高兴": "happy", "心情好": "happy",
}
QUOTED_TEXT = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|（[^）]*）|"[^"]*"')
SELF_REPORT = re.compile(
    r"(?:^|[，。！？；,!?;])\s*我(?:现在|刚才|今天)?(?:觉得|感觉|感到)?"
    r"(?:有一点|有点|有些|很|挺|特别|太)?("
    + "|".join(SELF_REPORTED_EMOTIONS)
    + r")(?:了)?(?=\s*(?:$|[，。！？；,!?;]|你为什么|你能|能不能|可以告诉我|请问))"
)


def reply_tone(question, *, emotion, risk_level):
    """Use ordinary wording during an active warning or with unavailable emotion."""
    if risk_level in (1, 2):
        return "neutral"
    if emotion is not None:
        return EMOTION_TONES.get(emotion, "neutral") if isinstance(emotion, str) else "neutral"
    match = SELF_REPORT.search(QUOTED_TEXT.sub("…", question))
    return EMOTION_TONES[SELF_REPORTED_EMOTIONS[match[1]]] if match else "neutral"


def format_reply(text, tone, provenance):
    marker = "【合成演示】" if provenance == "synthetic" else ""
    return marker + TONE_OPENINGS.get(tone, "") + text
