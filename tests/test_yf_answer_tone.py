"""Test emotion-conditioned driver replies without sending driver data."""
import json
import unittest

import httpx

from interaction.deepseek import DeepSeekAnswers, DeepSeekClient, VOICE_INSTRUCTIONS
from interaction.driver_questions import answer_question, draft_answer
from main import parse_args


QUESTION = "我的个人基线是什么？"
CONTEXT = {"schema_version": 1, "provenance": "synthetic",
           "baseline": {"values": {"ear_base": .31}}, "risk_level": None}
BASELINE_ANSWER = "当前个人 EAR 基线为 0.310。"


class AnswerToneTests(unittest.TestCase):
    def test_explicit_emotions_adjust_words_and_preserve_facts(self):
        for emotion, tone in {"anxious": "reassuring", "frustrated": "calm",
                              "sad": "supportive", "happy": "warm"}.items():
            with self.subTest(emotion=emotion):
                answer = draft_answer(QUESTION, CONTEXT, emotion=emotion)
                self.assertEqual(answer.tone, tone)
                self.assertTrue(answer.text.startswith("【合成演示】"))
                self.assertTrue(answer.text.endswith(BASELINE_ANSWER))
                self.assertNotEqual(answer.text, "【合成演示】" + BASELINE_ANSWER)
        self.assertEqual(answer_question(QUESTION, CONTEXT), "【合成演示】" + BASELINE_ANSWER)

    def test_self_report_and_missing_emotion(self):
        self.assertEqual(draft_answer(f"我现在有点紧张，{QUESTION}", CONTEXT).tone, "reassuring")
        self.assertEqual(draft_answer("我有点紧张你为什么提醒我", CONTEXT).tone, "reassuring")
        self.assertEqual(draft_answer(f"{QUESTION}我今天很开心。", CONTEXT).tone, "warm")
        for prefix in ("我没有紧张。", "乘客有点紧张。", "我有点紧张吗？", "乘客说“刚才，我有点紧张。”"):
            with self.subTest(prefix=prefix):
                self.assertEqual(draft_answer(prefix + QUESTION, CONTEXT).tone, "neutral")
        for emotion in ("neutral", "unknown", {"raw": "private note"}):
            with self.subTest(emotion=emotion):
                self.assertEqual(draft_answer(f"我有点紧张。{QUESTION}", CONTEXT, emotion=emotion).tone, "neutral")

    def test_deepseek_style_instruction_does_not_change_reported_facts(self):
        ctx = {**CONTEXT, "risk_level": 0, "identity": "verified", "current_events": [
            {"kind": "warning", "age_sec": 20, "event_type": "fatigue", "level": 2}]}
        question = "你为什么提醒我？"
        requests = []

        def on_request(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [
                {"finish_reason": "stop", "message": {"content": "A"}},
            ]})

        cloud = DeepSeekAnswers(DeepSeekClient("test", transport=httpx.MockTransport(on_request)))
        styled = cloud.answer_result(question, ctx, emotion="anxious", permitted=lambda: True)
        regular = cloud.answer_result(question, ctx, permitted=lambda: True)
        self.assertEqual((styled.source, styled.tone), ("deepseek", "reassuring"))
        self.assertIn("我先说清楚", styled.text)
        self.assertIn("疲劳", regular.text)
        self.assertEqual(requests[0]["messages"], requests[1]["messages"])
        self.assertEqual(requests[1]["messages"][0]["content"], VOICE_INSTRUCTIONS)
        self.assertEqual(requests[0]["messages"][1], requests[1]["messages"][1])
        self.assertNotIn("anxious", requests[0]["messages"][1]["content"])

    def test_risk_does_not_use_styled_answer_or_cloud(self):
        def unexpected_request(_request):
            self.fail("An active Decision warning must keep its local response")

        cloud = DeepSeekAnswers(DeepSeekClient("test", transport=httpx.MockTransport(unexpected_request)))
        for level in (1, 2):
            with self.subTest(level=level):
                ctx = {**CONTEXT, "risk_level": level, "identity": "verified"}
                result = cloud.answer_result("我有点着急。现在有什么风险？", ctx, emotion="anxious",
                                             permitted=lambda: True)
                self.assertEqual((result.source, result.tone), ("local_risk", "neutral"))
                self.assertEqual(result.text, answer_question("现在有什么风险？", ctx))

    def test_cloud_failure_retains_emotion_wording_offline(self):
        def unavailable(_request):
            return httpx.Response(503)

        client = DeepSeekClient("test", transport=httpx.MockTransport(unavailable))
        ctx = {**CONTEXT, "identity": "verified", "risk_level": 0, "current_events": [
            {"kind": "detected", "age_sec": 20, "event_type": "fatigue", "level": 1}]}
        result = DeepSeekAnswers(client).answer_result("查看驾驶历史", ctx, emotion="sad", permitted=lambda: True)
        self.assertEqual((result.source, result.tone), ("local_fallback", "supportive"))
        self.assertEqual(result.text, draft_answer("查看驾驶历史", ctx, emotion="sad").text)

    def test_replay_explicit_emotion_is_optional(self):
        options = ["--driver-review-out", "out", "--video", "test.mp4", "--register", "test.jpg",
                   "--ask", QUESTION]
        self.assertIsNone(parse_args(options).emotion)
        self.assertEqual(parse_args([*options, "--emotion", "happy"]).emotion, "happy")


if __name__ == "__main__":
    unittest.main()
