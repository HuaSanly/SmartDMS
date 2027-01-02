"""Local wording and temporary preferences for a verified driver's conversation."""
from dataclasses import dataclass
import re


EMOTION_TONES = {
    "neutral": "neutral",
    "anxious": "reassuring",
    "frustrated": "calm",
    "sad": "supportive",
    "happy": "warm",
}
TONE_OPENINGS = {
    "reassuring": "我先说清楚能确认的部分。",
    "calm": "我们先看事实。",
    "supportive": "我陪你一起看看。",
    "warm": "好呀，",
}
TONE_INSTRUCTIONS = {
    "reassuring": "用平缓的口语回应具体顾虑，先说能确认的事实，再说缺失的信息。避免保证安全。",
    "calm": "直接、平和地回答，再简短解释依据。遇到质疑先接住对方的疑问，避免争辩或责备。",
    "supportive": "用温和、简洁的口语，先回应对方的处境，再给一个可行的下一步。避免评价驾驶员。",
    "warm": "自然友好，允许轻快的口语回应，保留事实和不确定性。避免夸张赞扬。",
}
SELF_REPORTED_EMOTIONS = {
    "紧张": "anxious", "担心": "anxious", "焦虑": "anxious", "害怕": "anxious", "慌": "anxious",
    "烦": "frustrated", "烦躁": "frustrated", "生气": "frustrated", "着急": "frustrated",
    "难过": "sad", "沮丧": "sad", "失落": "sad", "心情不好": "sad", "不开心": "sad",
    "开心": "happy", "高兴": "happy", "心情好": "happy",
}
QUOTED_TEXT = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|（[^）]*）|"[^"]*"')
SELF_REPORT = re.compile(
    r"(?:^|[，。！？；,!?;])\s*我(?:现在|刚才|今天)?(?:觉得|感觉|感到|心里)?"
    r"(?:有一点|有点|有些|很|挺|特别|太|好)?("
    + "|".join(SELF_REPORTED_EMOTIONS)
    + r")(?:了)?(?=\s*(?:$|[，。！？；,!?;]|你为什么|你能|能不能|可以告诉我|请问|怎么办|为什么|帮我))"
)

EMPATHY = {
    "reassuring": "我们慢慢来。你最担心的是哪件事？",
    "calm": "你想先说说原因，还是让我帮你理一理？",
    "supportive": "我在听。你愿意说说发生了什么吗？",
    "warm": "真好！今天有什么让你开心的事？",
}
STYLE_NAMES = {"neutral": "简洁直接", "calm": "平和", "warm": "轻快", "supportive": "温和鼓励",
               "reassuring": "安抚"}
STYLE_COMMANDS = {
    "温柔": "supportive", "温和": "supportive", "鼓励": "supportive", "平和": "calm",
    "轻快": "warm", "活泼": "warm", "直接": "neutral", "安抚": "reassuring",
}


def _command(question):
    text = "".join(question.split()).strip("，。！、,.!")
    text = re.sub(r"^(?:你好小安|小安)[，,]?", "", text)
    text = re.sub(r"^(?:请|麻烦)?你?(?:能不能|可以|能|我想让你|我希望你|我喜欢你)?", "", text)
    return re.sub(r"(?:一点儿|一点|一些|点|些)?(?:好吗|可以吗|吧|吗)?[？?]?$", "", text)


@dataclass
class DialoguePreferences:
    """Only explicit requests change session settings. A self-report affects one reply."""
    style: str | None = None
    rate: int = 0
    brief: bool = False

    def effective_style(self, saved):
        return self.style or (saved if saved in STYLE_NAMES else "neutral")

    def respond(self, question, saved):
        command = _command(question)
        if command in ("恢复默认", "恢复默认设置", "恢复默认语气", "恢复原来的语气", "恢复原来的风格", "恢复原来"):
            self.style, self.rate, self.brief = None, 0, False
            return "已恢复档案里的播报风格和默认语速。"
        if command in ("我的语音偏好是什么", "我的播报偏好是什么", "我的对话偏好是什么",
                       "现在用什么语气", "现在是什么语气", "我的语音偏好", "我的播报偏好"):
            name = STYLE_NAMES[self.effective_style(saved)]
            speed = {-2: "偏慢", 0: "正常", 2: "偏快"}[self.rate]
            return f"当前风格是{name}，语速{speed}。" + ("我会尽量简短回答。" if self.brief else "")
        if command.startswith(("以后", "下次", "记住", "永久", "保存")):
            if any(word in command for word in ("语气", "语速", "风格", "偏好", "温柔", "说话", "播报", "说慢", "说快")):
                return "长期偏好请停车后在“管理我的档案”里保存播报风格。"
            return None
        command = re.sub(r"^(?:说话|回答|讲话|说|讲|语气|语速|声音|播报|回复|表达|对我说话)(?:的|得|要|更|再)?",
                         "", command)
        if command in STYLE_COMMANDS:
            self.style = STYLE_COMMANDS[command]
            return f"好，这次对话我会用{STYLE_NAMES[self.style]}的语气。"
        if command in ("慢", "快", "慢点说", "快点说", "放慢语速", "加快语速", "正常语速", "别说那么快"):
            self.rate = 0 if command == "正常语速" else (-2 if "慢" in command or "别" in command else 2)
            return {-2: "好，我会说慢一点。", 0: "已恢复正常语速。", 2: "好，我会说快一点。"}[self.rate]
        if command in ("简短", "简洁", "简单", "短", "说重点", "只说重点", "详细", "详细解释"):
            self.brief = command not in ("详细", "详细解释")
            return "好，我只说重点。" if self.brief else "好，我会多解释一些。"
        return None


def self_reported_emotion(question):
    match = SELF_REPORT.search(QUOTED_TEXT.sub("…", question))
    return SELF_REPORTED_EMOTIONS[match[1]] if match else None


def turn_emotion(question, detected):
    """A driver's own words take precedence over a tentative acoustic label."""
    return self_reported_emotion(question) or detected


def reply_tone(question, *, emotion, risk_level):
    """Use ordinary wording during an active warning or with unavailable emotion."""
    if risk_level in (1, 2):
        return "neutral"
    if emotion == "fearful":
        return "supportive"
    if emotion is not None:
        return EMOTION_TONES.get(emotion, "neutral") if isinstance(emotion, str) else "neutral"
    return EMOTION_TONES.get(self_reported_emotion(question), "neutral")


def emotion_only(question):
    text = question.strip().rstrip("，。！,!").strip()
    text = re.sub(r"[，,]?(?:怎么办|(?:你能|能不能|可以)?安慰我(?:一下|一会儿)?(?:吗|吧)?)[？?]?$", "", text)
    return SELF_REPORT.fullmatch(text) is not None


def format_reply(text, tone, provenance):
    marker = "【合成演示】" if provenance == "synthetic" else ""
    return marker + TONE_OPENINGS.get(tone, "") + text
