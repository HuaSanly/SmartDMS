"""Live lock transitions using frame timestamps, real trip memory and simulated trackers."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from identity import DriverProfile, FaceEncoder, IdentityService
from identity.service import IdentityResult
from personalization.yf_session import YfDriverSession
from pipeline import SmartDMSPipeline
from ui.desktop.cockpit.mapper import CockpitSmoother
from ui.desktop.session import Session


def result(status, user=None):
    return IdentityResult(status, DriverProfile(user) if user else None, (), 1, 0)


class DriverLifecycleTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.recognize = Mock(return_value=result("matched", "A"))
        self.trip = YfDriverSession(Path(root.name), self.recognize, source="synthetic")
        self.addCleanup(self.trip.close)
        self.pipe = SmartDMSPipeline({}, driver_session=self.trip)
        self.addCleanup(self.pipe.close)
        self.pipe.head_tracker = Mock()
        self.pipe.params["head_tracker"] = {"enabled": True}
        self.frame = np.zeros((160, 320, 3), np.uint8)
        self.desktop = Session()
        self.cockpit = CockpitSmoother()
        self.index = 0

    def step(self, now, face=True):
        self.index += 1
        if self.pipe.head_tracker is not None:
            self.pipe.head_tracker.run.return_value = {
                "detected": face, "face_bbox": (10, 10, 90, 90) if face else None,
            }
        state = self.pipe.process_frame(self.frame, self.index, now)
        self.desktop.update(state)
        self.cockpit.set_target(state)
        return state

    def test_known_lock_and_short_loss_preserve_session(self):
        self.assertEqual(self.step(0, False)["phase"], "no_driver")
        self.recognize.assert_not_called()
        for i in range(1, 21):
            state = self.step(i / 10)
            self.assertEqual(state["profile"]["user_id"], "A")
            self.assertEqual(state["driver_lock_state"], "locked_known")
        # 初始锁定时匹配 1 次，第 16 帧（间隔 15 帧）复核 1 次。
        self.assertEqual(self.recognize.call_count, 2)
        self.desktop.update(dict(state, behaviors=[{"label": "phone_use", "duration_sec": 1}],
                                 eye_gaze={"ear_avg": .25, "mar": .35}))
        session_id = self.trip.memory.session.session_id
        # 上次成功匹配在 t=1.6，t=6.5（间隔 4.9s < 5.0s）仍保持锁定。
        lost = self.step(6.5, False)
        self.assertEqual(lost["phase"], "monitoring")
        self.assertEqual(lost["profile"], state["profile"])
        self.assertEqual(self.cockpit.target.driver_lock_mode, "lost")
        # t=6.6 恢复人脸可见时触发复核并再次匹配 A，保留同一会话与事件曲线。
        self.assertEqual(self.step(6.6)["profile"]["user_id"], "A")
        self.assertEqual(self.cockpit.target.driver_lock_mode, "locked")
        self.assertEqual(self.trip.memory.session.session_id, session_id)
        self.assertEqual(self.desktop.count, 1)
        self.assertIn(.25, self.desktop.ear)
        self.assertIn(.35, self.desktop.mar)
        self.assertEqual(self.recognize.call_count, 3)

    def test_stranger_locks_then_upgrades_on_15th_frame_and_expires_on_loss(self):
        # 初始陌生人锁定，前 14 帧不重复调用识别；第 15 帧后复核升级为已注册驾驶员 B。
        self.recognize.side_effect = [result("low_similarity"), result("matched", "B")]
        for i in range(15):
            state = self.step(i / 10)
            self.assertIsNone(state["profile"])
            self.assertEqual(state["driver_lock_state"], "locked_stranger")
            self.assertEqual(state["phase"], "monitoring")
        self.recognize.assert_called_once()
        upgraded = self.step(1.5)
        self.assertEqual(upgraded["profile"]["user_id"], "B")
        self.assertEqual(upgraded["driver_lock_state"], "locked_known")
        self.assertEqual(self.recognize.call_count, 2)
        # 连续丢失满 5 秒后回退未锁定态。
        self.assertEqual(self.step(6.5, False)["driver_lock_state"], "unlocked")

    def test_known_unmatched_stranger_for_5s_falls_back_to_guest(self):
        self.trip.cloud = Mock()
        self.trip.cancel_dialogue = Mock()
        self.pipe.eye_tracker = Mock()
        self.pipe.params["eye_tracker"] = {"enabled": True}
        self.pipe.eye_tracker.run.return_value = {}
        self.assertEqual(self.step(0.0)["profile"]["user_id"], "A")
        self.assertTrue(self.trip.authorize_questions("A"))
        # 中途换成一个未注册陌生人（人脸持续可见但匹配失败）。
        self.recognize.return_value = result("low_similarity")
        for i in range(1, 50):
            state = self.step(i * 0.1)
            self.assertEqual(state["profile"]["user_id"], "A")
            self.assertEqual(state["driver_lock_state"], "locked_known")
        # 满 5.0 秒仍未匹配到原驾驶员 -> 回退访客状态，清空档案并撤销云端授权。
        demoted = self.step(5.0)
        self.assertIsNone(demoted["profile"])
        self.assertEqual(demoted["phase"], "monitoring")
        self.assertEqual(demoted["driver_lock_state"], "locked_stranger")
        self.assertIsNone(self.trip._owner)
        self.assertIsNone(self.trip._grant)
        self.trip.cancel_dialogue.assert_called()
        self.pipe.eye_tracker.reset.assert_called()

    def test_periodic_15_frame_rematch_switches_registered_drivers(self):
        self.trip.cloud = Mock()
        self.trip.cancel_dialogue = Mock()
        self.assertEqual(self.step(0.0)["profile"]["user_id"], "A")
        self.assertTrue(self.trip.authorize_questions("A"))
        # 中途换入已注册驾驶员 B：前 14 帧不调用识别，第 15 帧复核立即切换为 B。
        self.recognize.return_value = result("matched", "B")
        for i in range(1, 15):
            state = self.step(i * 0.05)
            self.assertEqual(state["profile"]["user_id"], "A")
        self.recognize.assert_called_once()
        switched = self.step(15 * 0.05)
        self.assertEqual(switched["profile"]["user_id"], "B")
        self.assertEqual(switched["driver_lock_state"], "locked_known")
        self.assertEqual(self.recognize.call_count, 2)
        self.assertIsNone(self.trip._grant)
        self.trip.cancel_dialogue.assert_called()

    def test_pose_bridges_short_loss_then_demotes_at_5s_and_resets_when_empty(self):
        behavior = self.pipe.behavior_tracker = Mock()
        self.pipe.params["behavior_tracker"] = {"enabled": True}
        behavior.run.return_value = []
        behavior.last_observation = {"driver_visible": True}
        self.step(0)
        self.trip.cloud = Mock()
        self.assertTrue(self.trip.authorize_questions("A"))
        self.trip.cancel_dialogue = Mock()
        self.pipe.eye_tracker = Mock()
        self.pipe.params["eye_tracker"] = {"enabled": True}
        self.pipe.eye_tracker.run.return_value = {}
        self.pipe.fatigue_detector = Mock()
        self.pipe.params["decision"] = {"enabled": True}
        self.pipe.fatigue_detector.evaluate.return_value = {}
        # 短暂遮挡（< 5s）由骨架维持跟踪与身份。
        bridged = self.step(3.0, False)
        self.assertTrue(bridged["driver_tracked"])
        self.assertEqual(bridged["profile"]["user_id"], "A")
        # 满 5s 仍无人脸匹配（即使骨架还在），回退到访客状态。
        demoted = self.step(5.0, False)
        self.assertIsNone(demoted["profile"])
        self.assertEqual(demoted["driver_lock_state"], "locked_stranger")
        self.assertIsNone(self.trip._owner)
        self.assertIsNone(self.trip._grant)
        self.trip.cancel_dialogue.assert_called()
        # 随后骨架也完全丢失满 5s -> 回退未锁定态，新人入镜重新识别为 B。
        behavior.last_observation = {"driver_lock": "lost", "head_is_non_driver": True}
        self.assertFalse(self.step(9.99)["driver_tracked"])
        expired = self.step(10.0, False)
        self.assertEqual(expired["phase"], "no_driver")
        self.assertIsNone(expired["profile"])
        self.assertEqual(expired["driver_lock_state"], "unlocked")
        self.assertEqual(self.cockpit.target.driver_lock_mode, "searching")
        behavior.last_observation = {}
        self.recognize.return_value = result("matched", "B")
        self.assertEqual(self.step(10.2)["profile"]["user_id"], "B")
        self.assertEqual(self.recognize.call_count, 2)

    def test_unavailable_gallery_and_custom_timeout(self):
        self.recognize.side_effect = sqlite3.OperationalError("unavailable")
        with SmartDMSPipeline({"identity": {"lock_lost_timeout_sec": 1.5}}) as configured:
            self.assertEqual(configured.lock_lost_timeout_sec, 1.5)
        self.pipe.lock_lost_timeout_sec = 1.5
        self.assertEqual(self.step(1)["driver_lock_state"], "locked_stranger")
        self.assertEqual(self.step(2.49, False)["phase"], "monitoring")
        self.assertEqual(self.step(2.5, False)["phase"], "no_driver")
        self.recognize.assert_called_once()

    def test_no_head_tracker_retries_frame_and_uses_body_visibility(self):
        self.pipe.head_tracker = None
        self.pipe.params["head_tracker"]["enabled"] = False
        behavior = self.pipe.behavior_tracker = Mock()
        self.pipe.params["behavior_tracker"] = {"enabled": True}
        behavior.run.return_value = []
        behavior.last_observation = {"driver_lock": "searching"}
        self.recognize.side_effect = [result("no_face"), result("matched", "A"), result("matched", "A")]
        self.assertEqual(self.step(0)["phase"], "no_driver")
        self.assertEqual(self.step(1)["profile"]["user_id"], "A")
        behavior.last_observation = {"driver_lock": "locked"}
        self.assertTrue(self.step(7)["driver_tracked"])
        self.assertEqual(self.recognize.call_count, 3)
        behavior.last_observation = {"driver_lock": "lost"}
        self.assertEqual(self.step(12)["driver_lock_state"], "unlocked")

    def test_continuous_handover_remains_opt_in(self):
        self.pipe.lock_lost_timeout_sec = 0
        self.recognize.side_effect = [result("matched", "A"), result("matched", "B"), result("matched", "B")]
        self.assertEqual(self.step(0)["profile"]["user_id"], "A")
        self.assertIsNone(self.step(.1)["profile"])
        self.assertEqual(self.step(.2)["profile"]["user_id"], "B")

    def test_transient_failures_retry(self):
        failures = ["no_face", "detection_error", "alignment_failed", "embedding_failed", "multiple_faces"]
        self.recognize.side_effect = [result(status) for status in failures] + [result("empty_gallery")]
        for i in range(len(failures)):
            self.assertEqual(self.step(i)["driver_lock_state"], "unlocked")
        self.assertEqual(self.step(6)["driver_lock_state"], "locked_stranger")
        self.step(7)
        self.assertEqual(self.recognize.call_count, len(failures) + 1)

    def test_primary_face_only_and_strict_enrollment(self):
        encoder = FaceEncoder.__new__(FaceEncoder)
        primary = np.array([12, 12, 68, 70, 24, 28, 66, 28, 44, 42, 27, 62, 62, 62, .99], np.float32)
        passenger = primary.copy()
        passenger[:14:2] += 160
        encoder.detect = Mock(return_value=(passenger, primary))
        encoder.align = Mock(return_value=np.zeros((112, 112, 3), np.uint8))
        embedding = np.ones(128, np.float32)
        encoder.embed = Mock(return_value=embedding)
        encoder.cosine = Mock(return_value=1.)
        repo = Mock()
        repo.gallery.return_value = [(DriverProfile("A"), embedding)]
        self.trip.recognize = IdentityService(encoder, repo).recognize
        self.assertEqual(encoder.analyze(self.frame).status, "multiple_faces")
        self.assertEqual(self.step(0)["profile"]["user_id"], "A")
        self.assertIs(encoder.align.call_args.args[1], primary)
        self.pipe.reset()
        encoder.detect.return_value = (passenger,)
        self.assertEqual(self.step(1)["driver_lock_state"], "unlocked")
        encoder.embed.assert_called_once()
