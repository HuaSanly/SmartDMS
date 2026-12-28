"""Controlled microphone/ASR endpoints, real pipeline, SQLite, Decision and VoiceManager."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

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
        for target in ("interaction.reply_speech.reply_wav", "interaction.voice_manager.windows_wav"):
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
        self.assertFalse(options.cloud_report)
        self.assertEqual(parse_args([*args, "--live-dialogue", "--dialogue-mic", "20"]).dialogue_mic, 20)


if __name__ == "__main__":
    unittest.main()
