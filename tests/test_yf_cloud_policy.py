"""Exercise the real SQLite session and HTTP serialization without a network connection."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from identity import DriverProfile
from identity.contracts import Calibration
from identity.service import IdentityResult
from interaction.cloud_policy import QuestionFields
from interaction.deepseek import DeepSeekAnswers, DeepSeekClient
from interaction.vehicle import VehicleState
from main import confirm_cloud, parse_args
from personalization.yf_session import YfDriverSession


QUESTION = "我叫测试姓名，刚从测试地址出来，车牌测试车牌，你为什么提醒我？"


class CloudPolicyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.requests = []
        self.on_send = None
        self.choice = "B"
        self.client = DeepSeekClient("test-credential", transport=httpx.MockTransport(self.send))
        self.session = YfDriverSession(self.folder, self.identify, source="synthetic",
                                       cloud=DeepSeekAnswers(self.client))
        self.addCleanup(self.session.close)
        self.index = 0
        self.frame("A", risk=2, event="distraction")
        self.frame("A", risk=0)

    def send(self, request):
        self.requests.append(request.content.decode())
        if self.on_send:
            self.on_send()
        return httpx.Response(200, json={"choices": [
            {"finish_reason": "stop", "message": {"content": self.choice}}
        ]})

    def identify(self, driver):
        if not driver:
            return IdentityResult("no_face", None, (), 0, 0)
        profile = DriverProfile(driver, name="测试姓名", voice_style="私人偏好",
                                seat_position_pct=37, cabin_temperature_c=23.5,
                                calibration=Calibration(ear_base=.234, blink_rate_base=19, source="synthetic"),
                                extra_params={"embedding": "测试人脸特征"})
        return IdentityResult("matched", profile, (), 1, 0)

    def frame(self, driver, *, risk=0, event=None):
        self.index += 1
        now = self.index * .25
        phase, profile = self.session.identify(driver, now)
        state = {"timestamp": now, "frame_id": self.index, "phase": phase, "profile": profile,
                 "risk_level": risk, "active_events": [{"type": event}] if event else [],
                 "llm_summary": {"quality": "partial"}, "eye_gaze": {"ear_avg": .348}}
        self.session.prepare_event(state, state)
        receipt = None
        if event:
            receipt = {"source": "local", "status": "played", "id": "A05",
                       "playback_id": f"test-{self.index}", "event_id": state["active_events"][0]["archive_event_id"]}
        self.session.record_frame(state, receipt)

    def payload(self, index=-1):
        body = json.loads(self.requests[index])
        return json.loads(body["messages"][1]["content"])

    def test_report_review_uses_only_the_verified_drivers_recorded_evidence(self):
        self.frame("A", risk=2, event="eyes_closed")
        self.frame("A")
        self.session.close()
        self.session.report()
        self.session.share_report(self.session.preview_report("A"))
        self.assertIn("哪一项", self.session.answer("我哪里做错了？")["text"])
        answer = self.session.answer("为什么这里说我疲劳违规呢？")
        self.assertIn("持续闭眼", answer["text"])
        self.assertIn("不能据此认定交通违规", answer["text"])
        self.assertIn("没有更具体", self.session.answer("为什么说我分心？")["text"])
        self.assertEqual(len(self.requests), 1)

    def test_review_does_not_attribute_someone_elses_events(self):
        self.frame("B")
        self.assertIn("尚未确认", self.session.answer("我哪里做错了")["text"])
        self.frame("B")
        self.assertIn("没有记录", self.session.answer("为什么说我违规")["text"])
        self.session.close()
        self.session.report()
        self.assertIn("没有记录", self.session.answer("我哪里做错了")["text"])
        self.assertFalse(self.requests)

    def test_intent_upload_is_separate_and_only_selects_local_answers(self):
        question = "我习惯把座位调到什么位置？"
        self.assertTrue(self.session.authorize_questions("A"))
        self.assertIn("没听懂", self.session.answer(question)["text"])
        self.assertFalse(self.requests)
        self.assertFalse(self.session.authorize_intent("B"))
        self.assertTrue(self.session.authorize_intent("A"))
        self.assertIn("23.5", self.session.answer("我平时喜欢车里多暖和？")["text"])
        self.assertIn("无法调节", self.session.answer("帮我把空调调到20度")["text"])
        self.assertFalse(self.requests)
        self.choice = "seat"
        answer = self.session.answer(question)
        self.assertEqual(answer["source"], "local")
        self.assertIn("37", answer["text"])
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(json.loads(self.requests[0])["messages"][1]["content"], question)
        self.assertNotIn("测试姓名", self.requests[0])
        self.choice = "执行车辆操作"
        self.assertIn("没听懂", self.session.answer(question)["text"])
        self.session.revoke_cloud()
        self.assertIn("没听懂", self.session.answer(question)["text"])
        self.assertEqual(len(self.requests), 2)

    def test_intent_revocation_discards_inflight_answer(self):
        self.assertTrue(self.session.authorize_intent("A"))
        self.choice = "seat"
        self.on_send = self.session.revoke_cloud
        answer = self.session.answer("我习惯把座位调到什么位置？")
        self.assertEqual((answer["source"], answer["text"]), ("discarded", ""))

    def test_vehicle_commands_require_parked_driver_confirmation_and_acknowledgment(self):
        from unittest.mock import Mock

        adapter = Mock()
        adapter.read_state.return_value = VehicleState(parked=True, navigation_hint="service_area_ahead")
        adapter.apply_parked.return_value = True
        self.session.vehicle = adapter
        self.assertIn("服务区", self.session.answer("前面有服务区吗")["text"])
        self.assertIn("确认调节", self.session.answer("帮我把空调调到20度")["text"])
        adapter.apply_parked.assert_not_called()
        self.assertIn("完成", self.session.answer("确认调节")["text"])
        self.assertEqual(adapter.apply_parked.call_args.args[0].value, 20)
        self.session.answer("确认调节")
        adapter.apply_parked.assert_called_once()
        self.session.answer("恢复我的座椅设置")
        adapter.read_state.return_value = VehicleState(parked=None)
        self.assertIn("停车", self.session.answer("确认调节")["text"])
        self.assertFalse(self.session.authorize_questions("A"))
        adapter.read_state.return_value = VehicleState(parked=True)
        self.session.answer("恢复我的座椅设置")
        self.frame("B")
        self.frame("B")
        self.session.answer("确认调节")
        adapter.apply_parked.assert_called_once()
        self.assertFalse(self.requests)

    def test_vehicle_rejects_out_of_range_temperature_and_expired_confirmation(self):
        from unittest.mock import Mock, patch

        adapter = Mock()
        adapter.read_state.return_value = VehicleState(parked=True)
        self.session.vehicle = adapter
        for temperature in (15, 31):
            self.assertIn("16到30", self.session.answer(f"把空调调到{temperature}度")["text"])
            self.assertIn("没有待确认", self.session.answer("确认调节")["text"])
        with patch("personalization.yf_session.monotonic", return_value=100) as clock:
            self.assertIn("确认调节", self.session.answer("把空调调到16度")["text"])
            clock.return_value = 130
            self.assertIn("没有待确认", self.session.answer("确认调节")["text"])
        adapter.apply_parked.assert_not_called()

    def test_default_local_and_authorization_is_per_trip(self):
        self.assertEqual(self.session.answer(QUESTION)["source"], "local")
        self.assertFalse(self.session.authorize_questions("B"))
        self.assertTrue(self.session.authorize_questions("A"))
        for question in (QUESTION, "你为什么提醒我？"):
            self.assertEqual(self.session.answer(question)["source"], "deepseek")
        for question in ("我的个人基线是多少？", "我现在状态怎么样？", "前方路况如何？", "你好"):
            self.assertEqual(self.session.answer(question)["source"], "local")
        self.assertEqual(len(self.requests), 2)
        self.session.close()
        self.assertFalse(self.session.authorize_questions("A"))
        self.session.report()
        self.assertEqual(len(self.requests), 2)
        self.assertIsNotNone(self.session.preview_report("A"))
        self.assertEqual(len(self.requests), 2)

    def test_actual_serialization_and_log_are_minimized(self):
        self.session.authorize_questions("A")
        with self.assertLogs(level="INFO") as logs:
            answer = self.session.answer(QUESTION, emotion="anxious", upstream={"road_condition": "clear"})
        self.assertEqual(answer["tone"], "reassuring")
        self.assertIn("不足以确认具体触发原因", answer["text"])
        self.assertEqual(self.payload(), {"intent": "解释最近提醒", "category": "注意力",
                                          "period": "最近一分钟", "evidence": "依据不足"})
        for private in ("测试姓名", "测试地址", "测试车牌", "测试人脸特征", "私人偏好", "0.234", "0.348",
                        "23.5", "anxious", "test-credential", "user_id", "session_id", "event_id"):
            self.assertNotIn(private, self.requests[0] + str(logs.output))

    def test_only_recorded_evidence_can_be_used(self):
        self.frame("A", risk=2, event="eyes_closed")
        self.frame("A")
        self.session.authorize_questions("A")
        answer = self.session.answer(QUESTION)
        self.assertEqual(self.payload()["evidence"], "持续闭眼")
        self.assertIn("持续闭眼", answer["text"])

    def test_missing_risk_pauses_and_revocation_invalidates(self):
        self.session.authorize_questions("A")
        for risk in (None, 1, 2):
            self.frame("A", risk=risk)
            self.session.answer(QUESTION)
        self.assertFalse(self.requests)
        self.frame("A")
        self.assertEqual(self.session.answer(QUESTION)["source"], "deepseek")
        self.session.revoke_cloud()
        self.session.answer(QUESTION)
        self.assertEqual(len(self.requests), 1)

    def test_loss_and_switch_require_a_new_grant(self):
        self.session.authorize_questions("A")
        for driver in (None, "A", "B", "B"):
            self.frame(driver)
            self.session.answer(QUESTION)
        self.assertEqual(self.requests, [])
        self.assertTrue(self.session.authorize_questions("B"))
        self.session.answer(QUESTION)
        self.assertEqual(self.requests, [])

    def test_late_reply_is_discarded(self):
        self.session.authorize_questions("A")
        for transition in (self.session.revoke_cloud, lambda: self.frame("A", risk=2), lambda: self.frame("B")):
            with self.subTest(transition=transition):
                self.on_send = transition
                result = self.session.answer(QUESTION)
                self.assertEqual((result["source"], result["text"]), ("discarded", ""))
                self.frame("A")
                self.session.authorize_questions("A")
        self.assertEqual(len(self.requests), 3)

    def test_report_preview_is_separate_and_only_for_last_verified_driver(self):
        self.frame(None, risk=2, event="fatigue")
        self.frame("B")
        self.frame("B", risk=2, event="phone_use")
        self.frame("B")
        self.assertIsNone(self.session.preview_report("B"))
        self.session.close()
        report = self.session.report()
        self.assertEqual(report["unique_detected_events"], 3)
        self.assertIsNone(self.session.preview_report("A"))
        preview = self.session.preview_report("B")
        self.assertEqual(self.requests, [])
        self.assertIsNone(self.session.share_report(replace(preview)))
        self.assertIn("使用手机", self.session.share_report(preview))
        self.assertIsNone(self.session.share_report(preview))
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.payload(), {"duration": "不足10分钟", "reminders": "1至2次",
                                          "category": "使用手机", "coverage": "部分观测缺失"})
        self.assertNotIn("注意力", report["deepseek_summary"])
        self.assertNotIn("疲劳", report["deepseek_summary"])

    def test_report_revocation_before_or_during_request(self):
        self.session.close()
        report = self.session.report()
        preview = self.session.preview_report("A")
        self.session.revoke_cloud()
        self.assertIsNone(self.session.share_report(preview))
        self.assertFalse(self.requests)
        self.on_send = self.session.revoke_cloud
        self.assertIsNone(self.session.share_report(self.session.preview_report("A")))
        self.assertNotIn("deepseek_summary", report)

    def test_timeout_preserves_local_answer(self):
        def timeout():
            raise httpx.ReadTimeout("test timeout")
        self.on_send = timeout
        self.session.authorize_questions("A")
        self.assertEqual(self.session.answer(QUESTION)["source"], "local_fallback")

    def test_network_failure_preserves_local_report_and_answer(self):
        def offline():
            raise httpx.ConnectError("offline")
        self.on_send = offline
        self.session.authorize_questions("A")
        result = self.session.answer(QUESTION)
        self.assertEqual(result["source"], "local_fallback")
        self.session.close()
        self.session.report()
        self.assertIsNone(self.session.share_report(self.session.preview_report("A")))
        self.assertIn("本地统计已保存", (self.folder / "trip_report.md").read_text(encoding="utf8"))

    def test_invalid_payload_and_response_are_rejected(self):
        with self.assertRaises(ValueError):
            self.client.complete(QuestionFields("测试姓名", "注意力", "最近一分钟", "依据不足"),
                                 permitted=lambda: True)
        self.assertEqual(self.requests, [])
        self.session.authorize_questions("A")
        self.choice = "你很安全，继续驾驶"
        result = self.session.answer(QUESTION)
        self.assertEqual(result["source"], "local_fallback")
        self.assertNotIn(self.choice, result["text"])

    def test_cli_flags_are_independent_and_noninteractive_is_local(self):
        options = ["--driver-review-out", "out", "--video", "test.mp4", "--register", "test.jpg",
                   "--ask", QUESTION]
        for flag in ("--deepseek", "--cloud-qa", "--cloud-report"):
            args = parse_args([*options, flag])
            self.assertEqual((args.cloud_qa, args.cloud_report), (flag == "--cloud-qa", flag == "--cloud-report"))
        with patch("main.sys.stdin.isatty", return_value=False):
            self.assertFalse(confirm_cloud("notice"))


if __name__ == "__main__":
    unittest.main()
