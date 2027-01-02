"""Controlled microphone/ASR endpoints, real pipeline, SQLite, Decision and VoiceManager."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

import httpx
import numpy as np

from identity import DriverProfile, IdentityService, SQLiteIdentityRepository
from interaction import VoiceManager
from interaction.deepseek import DeepSeekAnswers, DeepSeekClient
from main import parse_args
from personalization.yf_session import YfDriverSession
from pipeline import SmartDMSPipeline
from tests.test_dialogue import ASR, AudioInput, Detector, Player
from tests.test_yf_voice_preemption import AlertFixture, EyeFixture, HeadFixture
from tests.yf_driver_profile_demo import DRIVERS, SyntheticEncoder
from utils import load_params


class LiveDialogueFixture(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.start_trip(Path(temp.name))

    def start_trip(self, root, *, memory_db=None, identity_db=None):
        root.mkdir(parents=True, exist_ok=True)
        repo = SQLiteIdentityRepository(identity_db or root / "drivers.sqlite3")
        service = IdentityService(SyntheticEncoder(), repo)
        self.vectors = np.eye(3, 128, dtype=np.float32)
        for index, (driver, settings) in enumerate(DRIVERS.items()):
            if repo.get_profile(driver) is None:
                service.register(DriverProfile(driver), [self.vectors[index]])
                repo.update_settings(driver, settings, calibration_source="synthetic")
        self.requests = []
        self.hold = Event()
        self.hold.set()
        self.addCleanup(self.hold.set)
        client = DeepSeekClient("test", transport=httpx.MockTransport(self.respond))
        self.session = YfDriverSession(root, service.recognize, source="synthetic", cloud=DeepSeekAnswers(client),
                                       memory_db=memory_db)
        self.addCleanup(self.session.close)
        self.mic = AudioInput(None, None)
        self.player = Player()
        self.manager = VoiceManager({"dialogue": {"echo_guard_sec": .01, "poll_sec": .01}},
                                    player=self.player, library=AlertFixture(b"warning"))
        self.eye = EyeFixture()
        self.index = 0
        params = {"decision": load_params()["decision"], "interaction": {"enabled": True}}
        self.pipeline = SmartDMSPipeline(params, driver_session=self.session, voice_manager=self.manager)
        self.addCleanup(self.pipeline.close)
        self.pipeline.head_tracker = HeadFixture()
        self.pipeline.eye_tracker = self.eye
        self.pipeline.params["head_tracker"] = self.pipeline.params["eye_tracker"] = {"enabled": True}
        for name, value in (("WakeWordDetector", Detector), ("StreamingASR", ASR),
                            ("Microphone", lambda *_: self.mic)):
            mock = patch("interaction.dialogue.manager." + name, value)
            mock.start()
            self.addCleanup(mock.stop)
        for target in ("interaction.reply_speech.reply_wav", "interaction.voice_manager.windows_wav",
                       "interaction.dialogue.manager.mac_reply_wav"):
            mock = patch(target, side_effect=lambda text, *args, **kwargs: text.encode())
            mock.start()
            self.addCleanup(mock.stop)
        self.step(65)
        self.assertFalse(self.manager.get_dialogue_status()["bridge_bound"])
        self.pipeline.start_driver_dialogue().result(2)
        self.wait("IDLE")

    def respond(self, request):
        self.requests.append(json.loads(json.loads(request.content)["messages"][1]["content"]))
        self.hold.wait(3)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "B"}}]})

    def step(self, count=1, driver=0):
        for _ in range(count):
            self.index += 1
            state = self.pipeline.process_frame(self.vectors[driver], self.index, self.index / 10)
        return state

    def wait(self, expected):
        limit = monotonic() + 3
        while monotonic() < limit:
            if self.manager.get_dialogue_status()["state"] == expected:
                return
            sleep(.005)
        self.fail(str(self.manager.get_dialogue_status()))

    def ask(self, question):
        self.player.release.clear()
        self.mic.blocks.put("wake")
        self.mic.blocks.put((question[:2], False))
        self.mic.blocks.put((question, True))

    def spoken(self, question):
        self.ask(question)
        result = self.player.starts.get(timeout=3).decode()
        self.wait("SPEAKING")
        self.player.release.set()
        self.wait("IDLE")
        return result

    def history(self):
        self.eye.closed = True
        self.assertEqual(self.step(12)["risk_level"], 1)
        self.eye.closed = False
        self.assertEqual(self.step(800)["risk_level"], 0)
        self.wait("IDLE")


class LiveDialogueTests(LiveDialogueFixture):
    def test_temporary_preferences_emotion_and_driver_switch(self):
        self.assertEqual(self.session.answer("我的个人基线是多少")["tone"], "calm")
        self.assertIn("温和", self.spoken("温柔一点"))
        self.assertIn("慢", self.spoken("小安，你能不能说慢一点？"))
        self.assertIn("重点", self.session.answer("回答简短一点")["text"])
        self.assertIn("偏慢", self.spoken("我的语音偏好是什么"))
        self.assertIn("我在听", self.spoken("我今天有点难过"))
        self.assertEqual(self.session.answer("我有点紧张，能安慰我一下吗？")["tone"], "reassuring")
        self.assertEqual(self.session.answer("我很开心")["tone"], "warm")
        with patch("interaction.reply_speech.reply_wav", side_effect=lambda text, **kwargs: text.encode()) as render:
            self.assertIn("0.218", self.spoken("我的个人基线是多少"))
            self.assertEqual(render.call_args.kwargs["tone"], "supportive")
            self.assertEqual(render.call_args.kwargs["rate"], -2)
        self.assertEqual(self.session.identity.profile.voice_style, "calm")
        self.assertEqual(self.session.answer("我没那么紧张，我的个人基线是多少")["tone"], "supportive")
        self.assertIn("管理我的档案", self.session.answer("以后都说慢一点")["text"])
        self.step(65, driver=1)
        result = self.session.answer("我的个人基线是多少")
        self.assertEqual((result["tone"], result["rate"]), ("warm", 0))
        self.assertNotIn("简短", self.session.answer("我的语音偏好是什么")["text"])
        self.assertFalse(self.requests)

    def test_report_assistant_uses_local_preferences_without_sending_commands(self):
        from personalization.driver_dialogue import DriverDialogueBridge

        self.history()
        self.pipeline.close()
        self.session.close()
        self.session.report()
        requests = []

        def respond(request):
            requests.append(json.loads(request.content)["messages"])
            return httpx.Response(200, json={"choices": [
                {"finish_reason": "stop", "message": {"content": "可以听听轻音乐。"}}]})

        client = DeepSeekClient("test", transport=httpx.MockTransport(respond))
        bridge = DriverDialogueBridge(self.session, review=True, assistant=client, context=True)
        self.addCleanup(bridge.close)

        def ask(text):
            bridge.submit_text({"user_id": "test-A", "request_id": "reply", "text": text})
            deadline = monotonic() + 2
            while monotonic() < deadline:
                result = bridge.poll_reply("reply")
                if result is not None:
                    return result
                sleep(.005)
            self.fail("No reply")

        full = ask("第一条为什么这么判？")
        for question in ("温柔一点", "说慢一点", "简短一点", "我有点紧张", "我的语音偏好是什么"):
            self.assertEqual(ask(question)["status"], "completed")
        self.assertFalse(requests)
        short = ask("第一条为什么这么判？")
        self.assertLess(len(short["text"]), len(full["text"]))
        self.assertIn("持续闭眼", short["text"])
        reply = ask("推荐一首歌")
        self.assertEqual((reply["tone"], reply["rate"]), ("supportive", -2))
        self.assertIn("温和", requests[0][0]["content"])
        self.assertIn("30字", requests[0][0]["content"])
        self.assertNotIn("本轮需要简短安慰", requests[0][0]["content"])
        self.assertEqual(requests[0][1]["content"], "推荐一首歌")
        self.assertNotIn("test-A", str(requests))
        ask("恢复默认")
        reply = ask("今天聊点什么")
        self.assertEqual((reply["tone"], reply["rate"]), ("calm", 0))
        self.assertNotIn("30字", requests[1][0]["content"])

    def test_report_cloud_keeps_voice_preferences_and_per_turn_emotion(self):
        from personalization.driver_dialogue import DriverDialogueBridge

        self.pipeline.close()
        self.session.close()
        self.session.report()
        requests = []

        def respond(request):
            requests.append(json.loads(request.content)["messages"])
            return httpx.Response(200, json={"choices": [
                {"finish_reason": "stop", "message": {"content": "报告里有一次疲劳提醒。"}}]})

        client = DeepSeekClient("test", transport=httpx.MockTransport(respond))
        bridge = DriverDialogueBridge(self.session, review=True, assistant=client, report_chat=True)
        self.addCleanup(bridge.close)

        def ask(text, emotion=None):
            request = {"user_id": "test-A", "request_id": "reply", "text": text}
            if emotion:
                request["emotion"] = emotion
            bridge.submit_text(request)
            deadline = monotonic() + 2
            while (reply := bridge.poll_reply("reply")) is None:
                self.assertLess(monotonic(), deadline)
                sleep(.005)
            self.assertEqual(reply["status"], "completed")
            return reply

        for text in ("温柔一点", "说慢一点", "简短一点"):
            ask(text)
        self.assertFalse(requests)
        reply = ask("为什么提醒我？", "frustrated")
        self.assertEqual((reply["tone"], reply["rate"]), ("calm", -2))
        self.assertEqual(reply["text"], "我理解你想弄清楚。报告里有一次疲劳提醒。")
        self.assertIn("30字", requests[0][0]["content"])
        self.assertNotIn("frustrated", str(requests))
        self.assertIn("本轮需要简短安慰", requests[0][0]["content"])
        self.assertIn("接住对方的疑问", requests[0][0]["content"])
        ask("说慢一点")
        self.assertEqual(len(requests), 1)
        self.assertEqual(ask("那次持续多久？")["tone"], "supportive")
        self.assertNotIn("本轮需要简短安慰", requests[1][0]["content"])
        self.assertEqual(requests[1][1]["content"], "为什么提醒我？")
        self.assertEqual(requests[1][2]["content"], "我理解你想弄清楚。报告里有一次疲劳提醒。")
        self.assertEqual(requests[1][-1]["content"], "那次持续多久？")
        self.assertEqual(ask("我有点紧张，为什么这么判？", "happy")["tone"], "reassuring")
        self.assertEqual(ask("为什么这么判？", "fearful")["tone"], "supportive")
        self.assertNotIn("fearful", str(requests))
        self.assertEqual(ask("我害怕，为什么这么判？", "fearful")["tone"], "reassuring")
        self.assertEqual(ask("恢复默认")["rate"], 0)
        self.assertEqual(ask("再讲一下")["tone"], "calm")
        self.assertNotIn("30字", requests[-1][0]["content"])
        sad = ask("为什么提醒我？", "sad")
        self.assertEqual(sad["tone"], "supportive")
        self.assertEqual(sad["text"], "我陪你一起看。报告里有一次疲劳提醒。")
        self.assertIn("温柔的陪伴", requests[-1][0]["content"])
        self.assertEqual(ask("为什么提醒我？", "happy")["tone"], "warm")
        self.assertNotIn("本轮需要简短安慰", requests[-1][0]["content"])
        self.assertEqual(ask("我有点难过，为什么提醒我？", "happy")["tone"], "supportive")
        self.assertIn("温柔的陪伴", requests[-1][0]["content"])
        explicit = ask("我有点难过，为什么提醒我？")
        self.assertEqual(explicit["tone"], "supportive")
        self.assertIn("温柔的陪伴", requests[-1][0]["content"])
        self.assertTrue(explicit["text"].endswith("报告里有一次疲劳提醒。"))

    def test_review_uses_configured_key_without_extra_flag_and_honors_local_override(self):
        from main import review_dialogue

        params = load_params()
        options = ["--video", "test.mp4", "--review-voice"]
        with (patch("interaction.deepseek.local_api_key", return_value="test") as key,
              patch("personalization.driver_dialogue.run_report_voice") as run,
              patch("main.confirm_cloud", return_value=False) as confirm):
            review_dialogue(self.session, parse_args(options), params)
            self.assertIsInstance(run.call_args.kwargs["assistant"], DeepSeekClient)
            confirm.assert_not_called()
            key.reset_mock()
            for flag in ("--review-local", "--review-assistant"):
                review_dialogue(self.session, parse_args([*options, flag]), params)
                self.assertIsNone(run.call_args.kwargs["assistant"])
            key.assert_not_called()
            key.return_value = ""
            run.reset_mock()
            self.assertEqual(review_dialogue(self.session, parse_args(options), params), 1)
            run.assert_not_called()

    def test_acoustic_emotion_is_opt_in_for_report_voice_only(self):
        from personalization.driver_dialogue import run_report_voice

        self.pipeline.close()
        self.session.close()
        self.session.report()
        config = load_params()["interaction"]
        live = VoiceManager(config, player=self.player, library=AlertFixture(b"warning"))
        self.addCleanup(live.close)
        self.assertFalse(live.dialogue.cfg.emotion_enabled)
        backend = Mock(engine="moss", timeout_sec=45)
        with (patch("interaction.VoiceManager") as manager,
              patch("interaction.deepseek.local_api_key", return_value="test"),
              patch("interaction.tts_backend.open_review_backend", return_value=backend) as open_backend,
              patch("personalization.driver_dialogue.prepare_speech_runtime"),
              patch("builtins.print")):
            run_report_voice(self.session, config, seconds=0)
            self.assertTrue(manager.return_value.set_llm_bridge.call_args.args[0].report_chat)
            self.assertEqual(open_backend.call_args.args[0]["engine"], "moss")
            self.assertIs(manager.return_value.dialogue.reply_backend, backend)
            self.assertGreater(manager.call_args.args[0]["llm_ttl_sec"], backend.timeout_sec)
            self.assertFalse(manager.call_args.args[0]["dialogue"]["emotion_enabled"])
            run_report_voice(self.session, {**config, "review_emotion_enabled": True}, seconds=0, assistant=None)
            self.assertFalse(manager.return_value.set_llm_bridge.call_args.args[0].report_chat)
            self.assertTrue(manager.call_args.args[0]["dialogue"]["emotion_enabled"])
        self.assertNotIn("emotion_enabled", config["dialogue"])

    def test_report_cloud_conversation_uses_only_own_evidence_and_keeps_two_turns(self):
        from personalization.driver_dialogue import DriverDialogueBridge

        self.history()
        self.pipeline.close()
        self.session.close()
        self.session.report()
        requests = []

        def respond(request):
            requests.append(json.loads(request.content)["messages"])
            if len(requests) == 4:
                return httpx.Response(503)
            return httpx.Response(200, json={"choices": [
                {"finish_reason": "stop", "message": {"content": "这是报告中的一条疲劳提醒。"}}]})

        client = DeepSeekClient("test", transport=httpx.MockTransport(respond))
        bridge = DriverDialogueBridge(self.session, review=True, assistant=client, report_chat=True)
        self.addCleanup(bridge.close)
        for i, question in enumerate(("我哪里做错了？", "它持续了多久？", "早安", "第一条为什么这么判？")):
            key = str(i)
            bridge.submit_text({"user_id": "test-A", "request_id": key, "text": question})
            deadline = monotonic() + 2
            while (result := bridge.poll_reply(key)) is None:
                self.assertLess(monotonic(), deadline)
                sleep(.005)
            if i < 3:
                self.assertTrue(result["continue_listening"])
                self.assertIn("这是报告", result["text"])
            else:
                self.assertFalse(result["continue_listening"])
                self.assertIn("DeepSeek 请求失败", result["text"])
        self.assertEqual(len(requests), 4)
        self.assertIn('"报告来源": "模拟演示"', requests[0][0]["content"])
        self.assertIn("事件编号", requests[0][0]["content"])
        self.assertIn("判定门槛秒", requests[0][0]["content"])
        self.assertEqual(requests[1][1]["content"], "我哪里做错了？")
        self.assertEqual(requests[1][-1]["content"], "它持续了多久？")
        self.assertEqual(len(requests[-1]), 6)
        self.assertEqual(requests[-1][1]["content"], "它持续了多久？")
        for private in ("test-A", "test-B", "0.218", "22.5", "user_id", "trip_id", "event_id"):
            self.assertNotIn(private, str(requests))
        self.assertFalse(bridge._history)
        bridge.submit_text({"user_id": "test-A", "request_id": "end", "text": "结束对话"})
        self.assertTrue(bridge.finished.is_set())
        self.assertEqual(len(requests), 4)

    def test_report_voice_continues_without_a_second_wake_word(self):
        from personalization.driver_dialogue import DriverDialogueBridge

        self.history()
        self.pipeline.close()
        self.session.close()
        self.session.report()
        bridge = DriverDialogueBridge(self.session, review=True)
        self.addCleanup(bridge.close)
        voice = VoiceManager({"dialogue": {"continuous": True, "echo_guard_sec": .01, "poll_sec": .01}},
                             library=AlertFixture(b"warning"), player=self.player)
        self.addCleanup(voice.close)
        self.manager = voice
        voice.set_llm_bridge(bridge)
        voice.sync_risk({"risk_level": 0}, "test-A")
        voice.start_dialogue().result(2)
        self.wait("IDLE")
        self.ask("第一条为什么这么判？")
        self.assertIn("第1条", self.player.starts.get(timeout=2).decode())
        self.player.release.set()
        self.wait("LISTENING")
        self.assertIsNone(voice.get_dialogue_status()["keyword"])
        self.mic.blocks.put(("为什么是一级？", True))
        self.assertIn("第1条", self.player.starts.get(timeout=2).decode())
        self.wait("LISTENING")
        self.mic.blocks.put(("疲劳是不是需要多睡觉？", True))
        self.assertIn("睡够有帮助", self.player.starts.get(timeout=2).decode())
        self.wait("LISTENING")
        self.mic.blocks.put(("今天有什么新闻？", True))
        self.assertIn("本地复盘", self.player.starts.get(timeout=2).decode())
        self.wait("IDLE")
        self.assertFalse(self.requests)
        self.session.revoke_cloud()
        with self.assertRaises(ValueError):
            self.session.capture_report_question("test-A")

    def test_report_wake_greeting_goes_to_deepseek_then_listens_for_question(self):
        from personalization.driver_dialogue import DriverDialogueBridge

        self.pipeline.close()
        self.session.close()
        self.session.report()
        requests = []

        def respond(request):
            requests.append(json.loads(request.content)["messages"][-1]["content"])
            return httpx.Response(200, json={"choices": [
                {"finish_reason": "stop", "message": {"content": "我在，请说。"}}]})

        client = DeepSeekClient("test", transport=httpx.MockTransport(respond))
        bridge = DriverDialogueBridge(self.session, review=True, assistant=client, report_chat=True)
        self.addCleanup(bridge.close)
        voice = VoiceManager({"dialogue": {"continuous": True, "echo_guard_sec": .01, "poll_sec": .01}},
                             library=AlertFixture(b"warning"), player=self.player)
        self.addCleanup(voice.close)
        self.manager = voice
        voice.set_llm_bridge(bridge)
        voice.sync_risk({"risk_level": 0}, "test-A")
        voice.start_dialogue().result(2)
        self.wait("IDLE")
        self.ask("小安")
        self.assertEqual(self.player.starts.get(timeout=2).decode(), "我在，请说。")
        self.player.release.set()
        self.wait("LISTENING")
        self.mic.blocks.put(("为什么说我闭眼了？", True))
        self.player.starts.get(timeout=2)
        self.assertEqual(requests, ["你好小安", "为什么说我闭眼了？"])

    def test_report_assistant_only_sends_the_unmatched_question(self):
        from personalization.driver_dialogue import DriverDialogueBridge

        self.pipeline.close()
        self.session.close()
        self.session.report()
        requests = []

        def reply(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [
                {"finish_reason": "stop", "message": {"content": "你好，很高兴和你聊天。"}}]})

        client = DeepSeekClient("test", transport=httpx.MockTransport(reply))
        bridge = DriverDialogueBridge(self.session, review=True, assistant=client)
        self.addCleanup(bridge.close)
        for question in ("我哪里做错了？", "你看得到我的驾驶报告吗？", "请解释一下低头闭眼",
                         "疲劳是不是需要多睡觉？", "你好"):
            bridge.submit_text({"user_id": "test-A", "request_id": "reply", "text": question})
            limit = monotonic() + 2
            while True:
                result = bridge.poll_reply("reply")
                if result is not None:
                    break
                self.assertLess(monotonic(), limit)
                sleep(.005)
        self.assertIn("很高兴", result["text"])
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["messages"][1]["content"], "你好")
        self.assertNotIn("test-A", json.dumps(requests))
        bridge.submit_text({"user_id": "test-A", "request_id": "end", "text": "结束对话。"})
        self.assertTrue(bridge.finished.is_set())
        self.assertEqual(len(requests), 1)

        contextual = DriverDialogueBridge(self.session, review=True, assistant=client, context=True)
        self.addCleanup(contextual.close)
        requests.clear()
        for question in ("我叫小明", "你还记得吗", "可以再说一遍吗", "再讲一次", "我的驾驶报告怎么样", "你好"):
            contextual.submit_text({"user_id": "test-A", "request_id": "reply", "text": question})
            limit = monotonic() + 2
            while contextual.poll_reply("reply") is None:
                self.assertLess(monotonic(), limit)
                sleep(.005)
        self.assertEqual(len(requests), 5)
        self.assertEqual([m["content"] for m in requests[1]["messages"][1:]],
                         ["我叫小明", "你好，很高兴和你聊天。", "你还记得吗"])
        self.assertEqual(len(requests[3]["messages"]), 6)
        self.assertEqual(requests[3]["messages"][1]["content"], "你还记得吗")
        self.assertEqual(len(requests[-1]["messages"]), 2)
        self.assertNotIn("驾驶报告怎么样", json.dumps(requests, ensure_ascii=False))

    def test_post_warning_assist_and_driver_follow_up(self):
        self.manager._assist_enabled = True
        with patch("interaction.voice_manager.mac_reply_wav", side_effect=lambda text: text.encode()):
            self.eye.closed = True
            self.assertEqual(self.step(17)["risk_level"], 2)
            self.assertEqual(self.player.starts.get(timeout=2), b"warning")
            self.player.release.set()
            self.wait("PAUSED")
            limit = monotonic() + 2
            while (self.manager.get_playback_status() or {}).get("status") != "played":
                self.assertLess(monotonic(), limit)
                sleep(.005)
            self.step()
            self.eye.closed = False
            for _ in range(1800):
                if self.step()["risk_level"] == 0:
                    break
            else:
                self.fail("Risk did not recover")
            assist = self.player.starts.get(timeout=2).decode()
            self.assertIn("停车休息", assist)
            self.assertIn("要我解释吗", assist)
            self.wait("IDLE")
            self.step(10)
            self.assertTrue(self.player.starts.empty())
            self.assertIn("持续闭眼", self.spoken("好"))
            self.assertNotIn("持续闭眼", self.spoken("好"))
            self.assertFalse(self.requests)
            self.pipeline.close()
            self.session.close()
            self.assertEqual(self.session.report()["delivery"]["handoff_count"], 1)

    def test_cloud_vad_skips_local_recognition_and_replays_on_failure(self):
        from dataclasses import replace

        replies = iter((httpx.Response(200, json={"text": "我的语音偏好是什么"}), httpx.Response(503)))
        client = DeepSeekClient("test", transport=httpx.MockTransport(lambda request: next(replies)))
        self.assertTrue(self.session.authorize_transcription("test-A", client))
        self.manager.stop_dialogue().result(2)
        self.manager.dialogue.cfg = replace(self.manager.dialogue.cfg, cloud_vad=True)
        voiced = np.full(16000, .2, dtype=np.float32)
        with (patch("webrtcvad.Vad.is_speech", side_effect=lambda frame, rate: any(frame)),
              patch.object(ASR, "accept", return_value=("我的个人基线是多少", True)) as local):
            self.manager.start_dialogue().result(2)
            for expected in ("平和", "0.218"):
                self.player.release.clear()
                self.mic.blocks.put("wake")
                self.mic.blocks.put(voiced)
                self.mic.blocks.put(np.zeros(16000, dtype=np.float32))
                self.assertIn(expected, self.player.starts.get(timeout=3).decode())
                self.wait("SPEAKING")
                if expected == "平和":
                    local.assert_not_called()
                else:
                    self.assertEqual(local.call_count, 2)
                self.player.release.set()
                self.wait("IDLE")

    def test_transcription_is_separately_authorized_and_falls_back_locally(self):
        requests = []

        def respond(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(200, json={"text": "我的语音偏好是什么？"})
            return httpx.Response(503)

        client = DeepSeekClient("test", transport=httpx.MockTransport(respond))
        with patch.object(ASR, "accept", return_value=("我的个人基线是多少", True)):
            self.assertTrue(self.session.authorize_questions("test-A"))
            self.assertIn("0.218", self.spoken("test"))
            self.assertFalse(requests)
            self.assertFalse(self.session.authorize_transcription("test-B", client))
            self.assertTrue(self.session.authorize_transcription("test-A", client))
            for expected, source in (("平和", "deepseek"), ("0.218", "local_fallback")):
                self.player.release.clear()
                self.mic.blocks.put("wake")
                self.mic.blocks.put(np.zeros(640, dtype=np.float32))
                self.assertIn(expected, self.player.starts.get(timeout=3).decode())
                self.wait("SPEAKING")
                self.assertEqual(self.manager.get_dialogue_status()["asr_source"], source)
                self.player.release.set()
                self.wait("IDLE")
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0].url.path, "/v1/tools/asr")
            self.assertIn(b"RIFF", requests[0].content)
            self.assertNotIn(b"test-A", requests[0].content)
            self.assertFalse(self.requests)
            self.session.revoke_cloud()
            self.assertIn("0.218", self.spoken("test"))
            self.assertEqual(len(requests), 2)

    def test_late_transcription_is_discarded_after_revocation(self):
        started = Event()
        self.hold.clear()

        def respond(request):
            started.set()
            self.hold.wait(2)
            return httpx.Response(200, json={"text": "我的语音偏好是什么"})

        client = DeepSeekClient("test", transport=httpx.MockTransport(respond))
        self.assertTrue(self.session.authorize_transcription("test-A", client))
        with patch.object(ASR, "accept", return_value=("我的个人基线是多少", True)):
            self.mic.blocks.put("wake")
            self.mic.blocks.put(np.zeros(640, dtype=np.float32))
            self.assertTrue(started.wait(2))
            self.session.revoke_cloud()
            self.wait("IDLE")
            self.hold.set()
            self.assertIn("0.218", self.spoken("test"))
            self.assertTrue(self.player.starts.empty())

    def test_switch_loads_only_the_confirmed_drivers_profile_and_history(self):
        self.assertIn("0.218", self.spoken("我的个人基线是多少"))
        self.assertIn("0.218", self.spoken("我的个人机线是多少"))
        self.assertIn("0.218", self.spoken("个人机械是什么"))
        self.assertIn("14", self.spoken("我的眨眼率基线是多少"))
        self.assertIn("35", self.spoken("我的座椅位置是多少"))
        self.assertIn("22.5", self.spoken("我的空调温度是多少"))
        self.assertIn("平和", self.spoken("我的语音偏好是什么"))
        self.assertIn("平和", self.spoken("我的语音偏偏偏偏好是什么"))
        self.history()
        self.assertIn("疲劳", self.spoken("查看驾驶历史"))
        self.assertIsNone(self.step(driver=1)["profile"])
        self.wait("IDLE")
        self.assertEqual(self.manager.get_reply_text(), "")
        self.assertEqual(self.step(65, driver=1)["profile"]["user_id"], "test-B")
        self.wait("IDLE")
        self.assertIn("0.327", self.spoken("我的个人基线是多少"))
        self.assertIn("25", self.spoken("我的空调温度是多少"))
        self.assertIn("没有检测事件", self.spoken("查看驾驶历史"))
        self.assertEqual(self.requests, [])

    def test_risk_interrupts_active_voice_answer(self):
        self.ask("我的个人基线是多少")
        self.assertIn("0.218", self.player.starts.get(timeout=3).decode())
        self.wait("SPEAKING")
        self.eye.closed = True
        state = self.step(17)
        self.assertEqual(state["risk_level"], 2)
        self.assertEqual(state["active_events"][0]["voice_id"], "A05")
        self.assertEqual(self.player.starts.get(timeout=3), b"warning")
        self.wait("PAUSED")
        self.assertEqual(self.manager.get_reply_text(), "")
        self.player.release.set()

    def test_cloud_consent_and_late_response_after_driver_switch(self):
        self.history()
        self.assertTrue(self.session.authorize_questions("test-A"))
        self.assertIn("疲劳", self.spoken("查看驾驶历史"))
        self.assertIn("22.5", self.spoken("我的空调温度是多少"))
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(set(self.requests[0]), {"intent", "category", "period", "evidence"})
        self.hold.clear()
        self.ask("查看驾驶历史")
        self.wait("WAITING_LLM")
        limit = monotonic() + 2
        while len(self.requests) < 2 and monotonic() < limit:
            sleep(.005)
        self.assertEqual(len(self.requests), 2)
        self.step(2, driver=1)
        self.hold.set()
        self.wait("IDLE")
        self.assertTrue(self.player.starts.empty())
        self.assertEqual(self.manager.get_reply_text(), "")
        self.assertFalse(self.session.authorize_questions("test-A"))
        self.assertIn("没有检测事件", self.spoken("查看驾驶历史"))
        self.assertEqual(len(self.requests), 2)

    def test_revoke_stops_current_answer_and_closing_releases_devices(self):
        self.assertTrue(self.session.authorize_questions("test-A"))
        self.ask("我的个人基线是多少")
        self.player.starts.get(timeout=3)
        self.wait("SPEAKING")
        self.session.revoke_cloud()
        self.wait("IDLE")
        self.assertEqual(self.manager.get_reply_text(), "")
        self.pipeline.close()
        self.assertTrue(self.mic.closed)
        self.assertFalse(self.manager.get_dialogue_status()["bridge_bound"])

    def test_cli_is_opt_in_and_does_not_automatically_authorize_cloud(self):
        args = ["--driver-review-out", "out", "--register", "test.jpg"]
        self.assertFalse(parse_args([*args, "--video", "video.mp4"]).live_dialogue)
        options = parse_args([*args, "--live-dialogue"])
        self.assertTrue(options.live_dialogue)
        self.assertFalse(options.cloud_qa)
        self.assertFalse(options.cloud_asr)
        with self.assertRaises(SystemExit):
            parse_args([*args, "--live-dialogue", "--cloud-asr"])
        options = parse_args([*args, "--live-dialogue", "--cloud-asr", "--qa-driver-id", "test-A"])
        self.assertTrue(options.cloud_asr)
        self.assertFalse(options.cloud_qa)
        self.assertFalse(options.cloud_report)
        self.assertEqual(parse_args([*args, "--live-dialogue", "--dialogue-mic", "20"]).dialogue_mic, 20)


if __name__ == "__main__":
    unittest.main()
