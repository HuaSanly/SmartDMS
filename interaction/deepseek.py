"""Opt-in DeepSeek chat for driver questions and trip summaries."""
import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path

from dotenv import dotenv_values
import httpx

from .cloud_policy import QuestionFields, ReportFields, audit, outbound, question_fields
from .driver_questions import draft_answer
from .generation import _facts
from .reply_tone import format_reply

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"
VOICE_INSTRUCTIONS = "为这条记录选择中文表达顺序，A 先说事件，B 先说时间。只返回 A 或 B。"
REPORT_INSTRUCTIONS = "为行程摘要选择顺序，A 先说时长和提醒次数，B 先说主要事件和观测完整性。只返回 A 或 B。"


def local_api_key():
    path = Path(__file__).resolve().parents[1] / ".env"
    values = dotenv_values(path, interpolate=False)
    return (os.getenv("DEEPSEEK_API_KEY") or values.get("DEEPSEEK_API_KEY") or "").strip()


class DeepSeekClient:
    def __init__(self, key, *, transport=None):
        if not key or any(char.isspace() for char in key):
            raise ValueError("Configure DEEPSEEK_API_KEY locally")
        self._key = key
        self._transport = transport

    def _post(self, path, timeout, **data):
        async def request():
            async with httpx.AsyncClient(base_url=BASE_URL, transport=self._transport, trust_env=False,
                                         follow_redirects=False, timeout=timeout) as client:
                response = await client.post(path, headers={"Authorization": f"Bearer {self._key}"}, **data)
                response.raise_for_status()
                return response.json()

        try:
            return asyncio.run(asyncio.wait_for(request(), timeout))
        except asyncio.TimeoutError as error:
            raise TimeoutError("DeepSeek request exceeded its deadline") from error

    def complete(self, fields, *, permitted):
        payload = outbound(fields)
        instruction = VOICE_INSTRUCTIONS if isinstance(fields, QuestionFields) else REPORT_INSTRUCTIONS
        if not permitted():
            raise ValueError("Cloud consent is not active")
        result = self._post("/chat/completions", 8, json={
            "model": MODEL, "thinking": {"type": "disabled"}, "max_tokens": 8, "temperature": 0,
            "messages": [{"role": "system", "content": instruction},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
        })
        choices = result["choices"]
        if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
            raise ValueError("Incomplete DeepSeek response")
        choice = choices[0]["message"]["content"].strip()
        if choice not in ("A", "B"):
            raise ValueError("Unsupported response")
        return choice


@dataclass(frozen=True)
class AnswerResult:
    text: str
    source: str
    tone: str = "neutral"


class DeepSeekAnswers:
    def __init__(self, client):
        self.client = client

    def _choose(self, fields, permitted):
        purpose = "question" if isinstance(fields, QuestionFields) else "report"
        if not permitted or not permitted():
            audit(purpose, "blocked")
            return None
        try:
            choice = self.client.complete(fields, permitted=permitted)
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError, AttributeError):
            audit(purpose, "fallback")
            return None
        if choice not in ("A", "B") or not permitted():
            audit(purpose, "discarded")
            return None
        audit(purpose, "accepted")
        return choice

    def answer(self, question, context, *, upstream=None, emotion=None, permitted=None):
        return self.answer_result(question, context, upstream=upstream, emotion=emotion,
                                  permitted=permitted).text

    def answer_result(self, question, context, *, upstream=None, emotion=None, permitted=None):
        fallback = draft_answer(question, context, upstream=upstream, emotion=emotion)
        facts = _facts(context)
        if facts["upstream_risk"] != 0 or context.get("identity") != "verified":
            source = "local_risk" if facts["upstream_risk"] in (1, 2) else "local"
            return AnswerResult(fallback.text, source, fallback.tone)
        fields = question_fields(question, facts)
        if fields is None or not permitted or not permitted():
            return AnswerResult(fallback.text, "local", fallback.tone)
        choice = self._choose(fields, permitted)
        if choice is None:
            return AnswerResult(fallback.text, "local_fallback", fallback.tone)
        reminder = fields.intent in ("解释最近提醒", "解释上次提醒")
        action = "记录了一次提醒" if reminder else "检测到一次事件"
        if choice == "A":
            answer = f"提醒类型为{fields.category}，{fields.period}{action}。" if reminder else (
                f"最近的记录属于{fields.category}类，{fields.period}{action}。")
        else:
            answer = f"{fields.period}{action}，类型是{fields.category}。"
        if reminder:
            answer += ("现有记录不足以确认具体触发原因。" if fields.evidence == "依据不足"
                       else f"记录的依据是{fields.evidence}。")
        return AnswerResult(format_reply(answer, fallback.tone, facts["provenance"]), "deepseek", fallback.tone)

    def report(self, fields: ReportFields, *, permitted=None):
        choice = self._choose(fields, permitted)
        if choice is None:
            return None
        counts = f"本次行程{fields.duration}，提醒{fields.reminders}。"
        category = f"主要事件类别为{fields.category}。" if fields.category != "无事件" else "未记录风险事件。"
        details = f"{category}{fields.coverage}。"
        return counts + details if choice == "A" else details + counts
