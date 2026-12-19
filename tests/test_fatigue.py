"""无需摄像头或模型权重的疲劳检测回归测试。"""

from __future__ import annotations

import json
import unittest
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import patch

from decision import FatigueDetector
from decision.config import FatigueConfig
from pipeline import SmartDMSPipeline
from utils import load_params


def frame(t, closed=False, pitch=0, labels=(), **obs):
    return {
        "timestamp": t, "phase": "monitoring",
        "eye_gaze": {"eyes_closed": closed},
        "head": {"detected": True, "euler_angles": {"pitch": pitch}},
        "behaviors": [{"label": label} for label in labels],
        "behavior_observation": {"state": "observed", **obs},
    }


def feed(detector, start, end, **kwargs):
    """以 10 Hz 发送含起止点的观测，两端单位为 0.1 秒。"""
    for i in range(start, end + 1):
        result = detector.evaluate(frame(i / 10, **kwargs))
    return result


class FatigueTests(unittest.TestCase):
    def setUp(self):
        self.d = FatigueDetector()

    def test_defaults_config_and_invalid_inputs(self):
        cfg = load_params()["decision"]["fatigue"]
        self.assertEqual(set(cfg), set(asdict(FatigueConfig())))
        self.assertEqual(FatigueDetector(cfg).cfg, FatigueConfig())
        for invalid in ({"group_caps": [40, 40, 30]}, {"min_coverage": 1.2}, {"max_gap_sec": 0},
                        {"closure_sec": [1, 1, 2, 3, 4]}, {"enter_scores": [10, 20, 30]},
                        {"blink_rate_base": False}, {"perclos_hold_sec": [0, float("inf")]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                FatigueDetector(invalid)
        for ts in (None, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.d.evaluate(frame(ts))

    def test_unknown_startup_warmup_and_input_unchanged(self):
        state = frame(0)
        before = deepcopy(state)
        f = self.d.evaluate(state)
        self.assertEqual(state, before)
        self.assertIsNone(f["is_fatigued"])
        self.assertEqual(f["candidate_level"], -1)
        self.assertEqual(feed(self.d, 1, 49)["fatigue_level"], -1)
        f = feed(self.d, 50, 50)
        self.assertFalse(f["is_fatigued"])
        self.assertTrue(f["quality"]["data_valid"])
        self.assertIsNone(f["scores"]["perclos_score"])
        self.assertIsNone(f["scores"]["blink_score"])
        json.dumps(f, allow_nan=False)

    def test_immediate_levels_at_different_frame_rates(self):
        for fps in (10, 20, 30):
            d = FatigueDetector()
            for i in range(fps * 2 + 1):
                f = d.evaluate(frame(1_800_000_000 + i / fps, True))
                expected = 3 if i >= fps * 2 else 2 if i >= fps * 1.5 else 1 if i >= fps else -1
                self.assertEqual(f["fatigue_level"], expected)
            self.assertEqual(f["fatigue_score"], 43)
            self.assertEqual(f["trigger_type"], "rule")
            self.assertEqual(f["metrics"]["long_closure_count_60s"], 1)
            self.assertIn("prolonged_closure", f["reasons"])
            self.assertEqual(len(f["reasons"]), len(set(f["reasons"])))

    def test_missing_and_occluded_samples_break_continuity(self):
        for sample in (frame(0.6, None), frame(0.6, True, occlusion_hint={"left_eye": True}),
                       frame(0.6, True, face_actions={"tilted_drinking": True}), frame(0.6, True, 38),
                       {**frame(0.6, True), "phase": "no_driver"}):
            self.d.reset()
            feed(self.d, 0, 5, closed=True)
            f = self.d.evaluate(sample)
            self.assertIsNone(f["metrics"]["current_eye_closure_sec"])
            self.assertIsNone(f["fatigue_score"])
            f = feed(self.d, 7, 12, closed=True)
            self.assertEqual(f["metrics"]["current_eye_closure_sec"], 0.5)
            self.assertEqual(f["metrics"]["long_closure_count_60s"], 0)
            self.assertEqual(f["quality"]["valid_observation_sec"], 1)
        f = self.d.evaluate(frame(1.6, True))
        self.assertEqual(f["metrics"]["current_eye_closure_sec"], 0)

    def test_no_double_count_across_gap_without_reopening(self):
        feed(self.d, 0, 15, closed=True)
        f = feed(self.d, 22, 37, closed=True)
        self.assertEqual(f["metrics"]["current_eye_closure_sec"], 1.5)
        self.assertEqual(f["metrics"]["moderate_closure_count_10s"], 1)
        self.assertNotIn("rapid_long_closures", f["reasons"])

    def test_hold_unknown_resume_and_driver_change(self):
        feed(self.d, 0, 20, closed=True, driver_id=1)
        f = feed(self.d, 21, 39, closed=None)
        self.assertEqual((f["fatigue_level"], f["trigger_type"]), (3, "hold"))
        self.assertFalse(f["quality"]["data_valid"])
        f = feed(self.d, 40, 40, closed=None)
        self.assertEqual(f["fatigue_level"], -1)
        self.assertIsNone(f["is_fatigued"])
        self.assertEqual(f["quality"]["last_valid_level"], 3)
        f = feed(self.d, 41, 100, driver_id=1)
        self.assertEqual(f["quality"]["observation_ratio"], 0.79)
        self.assertEqual(f["fatigue_level"], -1)
        f = feed(self.d, 101, 105, driver_id=1)
        self.assertEqual(f["quality"]["observation_ratio"], 0.8)
        self.assertEqual(f["fatigue_level"], 3)
        f = self.d.evaluate(frame(10.6, driver_id=2))
        self.assertEqual(f["quality"]["last_valid_level"], -1)
        self.assertEqual(f["metrics"]["long_closure_count_60s"], 0)

    def test_time_frame_and_identity_resets(self):
        for changes in ({"timestamp": 0.5}, {"frame_id": 2}, {"profile": {"user_id": "B"}}):
            self.d.reset()
            self.d.evaluate(dict(frame(1), frame_id=5, profile={"user_id": "A"}))
            f = self.d.evaluate(dict(frame(1.2), **changes))
            self.assertEqual(f["quality"]["valid_observation_sec"], 0)
        self.d.reset()
        self.assertEqual(self.d.evaluate(frame(5))["fatigue_level"], -1)

    def test_held_cached_events_counted_once_then_expire(self):
        labels = ["yawning", "eye_rubbing"]
        self.d.evaluate(frame(0, labels=labels, held_labels=labels))
        feed(self.d, 1, 12, labels=labels)
        self.d.evaluate(frame(1.3, labels=labels, held_labels=labels))
        f = self.d.evaluate(frame(1.4, labels=labels, cached=True))
        self.assertEqual(f["metrics"]["yawn_count_180s"], 1)
        self.d.evaluate(frame(1.5))
        f = self.d.evaluate(frame(1.6, labels=labels))
        self.assertEqual(f["metrics"]["eye_rubbing_count_180s"], 2)
        self.assertEqual(f["scores"]["yawn_score"], 6)
        self.assertEqual(self.d.evaluate(frame(180.2))["metrics"]["yawn_count_180s"], 1)
        self.assertEqual(self.d.evaluate(frame(182))["metrics"]["eye_rubbing_count_180s"], 0)

    def test_unavailable_and_unsupported_behaviors(self):
        f = feed(self.d, 0, 60, state="unavailable", labels=["yawning"])
        self.assertEqual(f["quality"]["detection_mode"], "partial")
        self.assertIsNone(f["scores"]["yawn_score"])
        self.assertIsNone(f["metrics"]["eye_rubbing_count_180s"])
        f = self.d.evaluate(frame(6.1, labels=["yawning"], unsupported_labels=["yawning"]))
        self.assertIsNone(f["scores"]["yawn_score"])
        f = self.d.evaluate(frame(6.2, labels=["phone_use", "smoking", "head_down"]))
        self.assertEqual(f["fatigue_score"], 0)
        self.assertEqual(f["reasons"], [])

    def test_nod_requires_closed_down_and_return(self):
        feed(self.d, 0, 10, pitch=23)
        self.assertEqual(self.d.evaluate(frame(1.1))["metrics"]["drowsy_nod_count_60s"], 0)
        for i in range(3):
            start = 12 + i * 10
            feed(self.d, start, start + 5, pitch=23, closed=True)
            feed(self.d, start + 6, start + 8, pitch=23)
            f = feed(self.d, start + 9, start + 9)
            self.assertEqual(f["metrics"]["drowsy_nod_count_60s"], i + 1)
        self.assertIn("repeated_nods", f["reasons"])
        self.assertEqual(f["fatigue_level"], 3)
        feed(self.d, 42, 50, pitch=22, closed=True)
        feed(self.d, 51, 75, pitch=22)
        self.assertEqual(self.d.evaluate(frame(7.6))["metrics"]["drowsy_nod_count_60s"], 3)

    def test_overlapping_head_and_closure(self):
        feed(self.d, 0, 6, closed=True)
        f = feed(self.d, 7, 14, pitch=25, closed=True)
        self.assertEqual(f["fatigue_level"], 1)
        self.assertEqual(f["metrics"]["down_closed_sec"], 0.7)
        self.assertEqual(feed(self.d, 15, 17, closed=True, pitch=25)["fatigue_level"], 2)
        f = feed(self.d, 18, 22, closed=True, pitch=25)
        self.assertIn("prolonged_down_closed", f["reasons"])
        self.assertEqual(f["fatigue_level"], 3)

    def test_repeated_closures_and_rolling_expiry(self):
        feed(self.d, 0, 15, closed=True)
        self.d.evaluate(frame(1.6))
        f = feed(self.d, 17, 32, closed=True)
        self.assertIn("rapid_long_closures", f["reasons"])
        self.assertEqual(f["fatigue_level"], 3)
        f = feed(self.d, 33, 132)
        self.assertEqual(f["metrics"]["max_eye_closure_sec_10s"], 0)
        self.assertEqual(f["metrics"]["long_closure_count_60s"], 2)
        self.assertEqual(feed(self.d, 133, 632)["metrics"]["long_closure_count_60s"], 0)

    def test_perclos_window_and_coverage(self):
        for i in range(301):
            f = self.d.evaluate(frame(i / 10, 10 <= i < 40))
        self.assertEqual(f["quality"]["valid_observation_sec"], 30)
        self.assertTrue(f["quality"]["perclos_ready"])
        self.assertEqual(f["metrics"]["perclos_60s"], 0.1)
        self.assertEqual(f["metrics"]["long_closure_ratio_60s"], 0.1)
        self.assertEqual(f["scores"]["perclos_score"], 5)
        feed(self.d, 301, 420, closed=None)
        f = feed(self.d, 421, 430)
        self.assertFalse(f["quality"]["perclos_ready"])
        self.assertIsNone(f["scores"]["perclos_score"])
        f = feed(self.d, 431, 1050)
        self.assertEqual(f["quality"]["valid_observation_sec"], 60)
        self.assertEqual(f["metrics"]["perclos_60s"], 0)

    def test_start_without_face_and_early_direct_trigger(self):
        self.d.evaluate({"timestamp": 0, "phase": "no_driver"})
        feed(self.d, 1000, 1020, closed=True)
        f = feed(self.d, 1021, 1049)
        self.assertEqual(f["quality"]["observation_ratio"], 1)
        self.assertEqual((f["fatigue_level"], f["trigger_type"]), (3, "hold"))
        self.assertEqual(feed(self.d, 1050, 1050)["fatigue_level"], 3)

    def test_repeated_and_combined_closures(self):
        for samples, yawns, reason, severity in (
                (8, 0, "repeated_closures", 1),
                (11, 0, "repeated_extended_closures", 2),
                (11, 3, "yawns_and_closures", 2)):
            self.d.reset()
            for i in range(60):
                labels = ["yawning"] if i in range(0, yawns * 2, 2) else []
                f = self.d.evaluate(frame(i / 10, i % 20 < samples and (not yawns or i < 40), labels=labels))
            self.assertIn(reason, f["reasons"])
            self.assertEqual(f["status"]["direct_level"], severity)

    def test_combined_perclos_rules(self):
        for i in range(451):
            labels = ["yawning"] if i in (10, 20, 30) else []
            f = self.d.evaluate(frame(i / 10, i % 10 < 4 or 311 <= i <= 322 or 381 <= i <= 392, labels=labels))
            if i == 300:
                self.assertIn("yawns_and_perclos", f["reasons"])
            if i == 449:
                self.assertNotIn("critical_perclos_and_closures", f["reasons"])
        self.assertIn("critical_perclos_and_closures", f["reasons"])
        self.assertEqual(f["status"]["direct_level"], 3)

    def test_high_perclos_requires_continuous_confirmation(self):
        # 短眨眼占比高，排除长闭眼直接升级的干扰。
        for i in range(401):
            f = self.d.evaluate(frame(i / 10, i % 10 in (2, 3, 4)))
            if i == 399:
                self.assertNotIn("sustained_perclos", f["reasons"])
        self.assertIn("sustained_perclos", f["reasons"])
        self.assertEqual(f["metrics"]["long_closure_ratio_60s"], 0)
        self.assertEqual(f["fatigue_level"], 2)

    def test_blink_requires_baseline_persistence_and_other_evidence(self):
        for i in range(301):
            state = frame(i / 10)
            state["eye_gaze"]["blink_rate"] = 24
            state["profile"] = {"blink_rate_base": 16}
            f = self.d.evaluate(state)
        self.assertEqual(f["scores"]["blink_score"], 0)
        for i in range(301, 308):
            state.update(timestamp=i / 10, eye_gaze={"eyes_closed": True, "blink_rate": 24})
            f = self.d.evaluate(state)
        self.assertEqual(f["scores"]["blink_score"], 5)

    def test_score_confirmation_and_interrupted_timer(self):
        for score, delay, level in [(20, 5, 1), (40, 3, 2), (60, 2, 3)]:
            d = FatigueDetector({"group_caps": [20, 20, 60], "yawn_points": [score] * 4})
            feed(d, 0, 50)
            feed(d, 51, 60, labels=["yawning"])
            d.evaluate(frame(6.1, None))
            f = feed(d, 62, 61 + 10 * delay)
            self.assertEqual(f["candidate_level"], level)
            self.assertLess(f["fatigue_level"], level)
            f = feed(d, 62 + 10 * delay, 62 + 10 * delay)
            self.assertEqual(f["fatigue_level"], level)
            self.assertEqual(f["trigger_type"], "score")

    def test_caps_and_recovery_history(self):
        d = FatigueDetector({"closure_points": [100] * 5, "yawn_points": [30] * 4, "nod_points": [30] * 3})
        feed(d, 0, 8, pitch=24, closed=True, labels=["yawning"])
        d.evaluate(frame(0.9))
        f = feed(d, 10, 30, closed=True)
        self.assertEqual(f["fatigue_score"], 100)
        feed(self.d, 0, 50)
        feed(self.d, 51, 71, closed=True)
        changes = []
        for i in range(72, 3501):
            f = self.d.evaluate(frame(i / 10))
            if f["status"]["level_changed"]:
                changes.append((i, f["fatigue_level"], f["trigger_type"]))
        self.assertEqual(changes, [(372, 2, "recovery"), (823, 1, "recovery"), (1424, 0, "recovery")])
        self.assertEqual(sum(f["status"]["level_seconds_300s"]), 300)


class PipelineTests(unittest.TestCase):
    def test_disabled(self):
        with SmartDMSPipeline({"decision": {"enabled": False}}) as pipe:
            state = pipe.process_frame(None, 0, 0)
            self.assertIsNone(state["fatigue"])
            self.assertNotIn("fatigue", state["latency_ms"])

    def test_after_feedback_no_alerts_and_reset(self):
        params = {key: {"enabled": True} for key in ("head_tracker", "eye_tracker", "behavior_tracker", "decision")}
        with (patch("pipeline.HeadTracker") as head,
              patch("perception.eye_tracker.EyeTracker") as eye,
              patch("perception.behavior_tracker.BehaviorTracker") as behavior,
              SmartDMSPipeline(params) as pipe):
            head.return_value.run.return_value = {"detected": True}
            eye.return_value.run.side_effect = lambda *a, **k: {"eyes_closed": True}
            behavior.return_value.run.return_value = [{"label": "phone_use"}]
            behavior.return_value.last_observation = {"state": "observed", "occlusion_hint": {"left_eye": True}}
            for i in range(12):
                state = pipe.process_frame(None, i, i / 10)
            self.assertEqual(state["fatigue"]["fatigue_level"], -1)
            behavior.return_value.last_observation = {"state": "observed"}
            for i in range(12, 33):
                state = pipe.process_frame(None, i, i / 10)
            self.assertEqual(state["fatigue"]["fatigue_level"], 3)
            self.assertIn("fatigue", state["latency_ms"])
            self.assertEqual((state["risk_level"], state["active_events"]), (0, []))
            pipe.reset()
            self.assertEqual(pipe.process_frame(None, 33, 3.3)["fatigue"]["fatigue_level"], -1)


if __name__ == "__main__":
    unittest.main()
