"""主流程与综合决策回归，使用上游已经确认的事件，不访问模型和网络。"""

import json
import unittest
from unittest.mock import patch

from decision import RiskDecision
from decision.behavior_risk import RiskConfig
from pipeline import SmartDMSPipeline
from ui.desktop.session import Session
from utils import load_params


def sample(t=0, f=0, *, labels=None, zone=None, reasons=None, **obs):
    return {
        "timestamp": t,
        "fatigue": {"fatigue_level": f, "quality": {"data_valid": f >= 0}},
        "eye_gaze": {"gaze_valid": zone is not None, "gaze_target": zone},
        "behaviors": [{"label": k, "duration_sec": v} for k, v in (labels or {}).items()],
        "behavior_observation": {"state": "observed", "reasons": reasons or {}, **obs},
    }


def voice(result):
    return result["active_events"][0]["voice_id"] if result["active_events"] else None


class RiskTests(unittest.TestCase):
    def test_desktop_marks_only_the_matching_behavior(self):
        session = Session()
        decision = RiskDecision()
        for t, duration in ((0, 1.4), (.1, 1.5), (.2, 1.6)):
            state = sample(t, labels={"phone_use": duration, "head_down": duration})
            state.update(decision.evaluate(state))
            session.update(state)
            self.assertEqual(session.count, 2)
            self.assertEqual(session.active["phone_use"].severe, duration >= 1.5)
            self.assertFalse(session.active["head_down"].severe)

        # 危险解除后的降级等待期，不能把全局风险赋给新出现的行为。
        state = sample(.3, labels={"drinking": .3})
        state.update(decision.evaluate(state))
        self.assertEqual(state["risk_level"], 2)
        session.update(state)
        self.assertFalse(session.active["drinking"].severe)

    def test_defaults_and_limits(self):
        config = load_params()["decision"]["risk"]
        self.assertTrue(config.pop("enabled"))
        self.assertEqual(RiskConfig(**config), RiskConfig())
        for cfg in ({"phone_sec": 0}, {"glance_sec": float("nan")}, {"repeat_count": 1.2}):
            with self.assertRaises(ValueError):
                RiskDecision(cfg)

    def test_matrix_and_minimal_json(self):
        for fatigue, expected in enumerate(((0, 1, 2), (1, 2, 2), (2, 2, 2), (2, 2, 2))):
            for labels, level in zip(({}, {"phone_use": 1}, {"phone_call": .55}), expected):
                result = RiskDecision().evaluate(sample(f=fatigue, labels=labels))
                self.assertEqual(result["risk_level"], level)
                summary = result["llm_summary"]
                self.assertEqual(set(summary), {"timestamp", "risk_level", "fatigue", "behaviors",
                                                "primary_risk", "quality", "voice"})
                self.assertNotIn("bbox", json.dumps(summary, allow_nan=False))
                if level < 2:
                    self.assertIsNone(voice(result))

    def test_decision_basis_distinguishes_duration_from_gaze(self):
        decision = RiskDecision({"phone_sec": 2.25})
        event = decision.evaluate(sample(labels={"phone_use": 2.5}))["active_events"][0]
        self.assertEqual(event["decision_basis"], {"rule": "duration", "observation": "phone_use",
                                                   "duration_sec": 2.5, "threshold_sec": 2.25})
        event = RiskDecision().evaluate(sample(labels={"phone_use": .3},
                                               reasons={"phone_use": ["gaze_on_phone"]}))["active_events"][0]
        self.assertEqual(event["decision_basis"]["rule"], "gaze_on_phone")
        self.assertNotIn("threshold_sec", event["decision_basis"])

    def test_behavior_duration_boundaries(self):
        for label, cutoff, zone, code in (
                ("phone_use", 1.5, None, "B01"), ("eating", 3, None, "D04"),
                ("drinking", 3, None, "D03"), ("smoking", 3, None, "D01"),
                ("driver_interference", 1, None, "E01"), ("head_down", 2.5, None, "C02"),
                ("look_right", 3, None, "C03"), ("head_turn_left", 3, None, "C03"),
                ("gaze_down", 2, "lap_phone_zone", "C02"),
                ("gaze_off_road", 2, "center_console", "C04"),
                ("gaze_off_road", 2, "off_road_other", "C01"),
                ("gaze_off_road", 3, "instrument_cluster", "C04"),
                ("gaze_off_road", 3, "left_mirror", "C03")):
            with self.subTest(label=label, zone=zone):
                d = RiskDecision()
                r = d.evaluate(sample(labels={label: cutoff - .01}, zone=zone))
                self.assertEqual(r["risk_level"], 1)
                self.assertEqual(voice(d.evaluate(sample(.01, labels={label: cutoff}, zone=zone))), code)

    def test_gaze_priority_and_dedup(self):
        for zone in ("road_ahead", "left_mirror"):
            r = RiskDecision().evaluate(sample(labels={"look_left": 1, "head_turn_left": 1}, zone=zone))
            self.assertEqual(r["risk_level"], 0)
        r = RiskDecision().evaluate(sample(labels={"head_down": .8, "phone_use": .8}))
        self.assertEqual(r["risk_level"], 1)
        s = sample(labels={"phone_use": .5, "head_down": 1, "gaze_down": 1, "gaze_off_road": 1},
                   reasons={"phone_use": ["gaze_on_phone"]}, zone="lap_phone_zone")
        r = RiskDecision().evaluate(s)
        self.assertEqual(voice(r), "B03")
        self.assertEqual(r["llm_summary"]["behaviors"], [{"type": "phone_use", "duration": .5}])
        s["fatigue"]["fatigue_level"] = 1
        self.assertEqual(voice(RiskDecision().evaluate(s)), "F01")

    def test_replay_confirmed_gaze_without_raw_eye_signal(self):
        s = sample(labels={"gaze_off_road": 2})
        self.assertIsNone(voice(RiskDecision().evaluate(s)))
        del s["eye_gaze"]
        self.assertEqual(voice(RiskDecision().evaluate(s)), "C01")

    def test_fatigue_evidence_never_double_counted(self):
        s = sample(f=1, labels={"eyes_closed": 1, "yawning": 1, "eye_rubbing": .5, "head_down": 1})
        s["eye_gaze"]["eyes_closed"] = True
        r = RiskDecision().evaluate(s)
        self.assertEqual(r["risk_level"], 1)
        self.assertEqual(r["llm_summary"]["behaviors"], [])
        s["fatigue"].update(fatigue_level=3, reasons=["prolonged_closure"], metrics={"current_eye_closure_sec": 2})
        s["behaviors"].append({"label": "possible_fight", "duration_sec": .3})
        self.assertEqual(voice(RiskDecision().evaluate(s)), "A05")
        s["fatigue"].update(reasons=["prolonged_down_closed"], metrics={"down_closed_sec": 1.5})
        self.assertEqual(voice(RiskDecision().evaluate(s)), "A07")

    def test_special_fatigue_reasons_and_hold(self):
        for reason, expected in (("repeated_nods", "A08"), ("rapid_long_closures", "A06"),
                                 ("yawns_and_closures", "A09"), ("sustained_perclos", "A10")):
            s = sample(f=2)
            s["fatigue"]["reasons"] = [reason]
            self.assertEqual(voice(RiskDecision().evaluate(s)), expected)
        s = sample(f=3)
        s["fatigue"]["trigger_type"] = "hold"
        r = RiskDecision().evaluate(s)
        self.assertEqual((r["risk_level"], voice(r)), (2, None))

    def test_combinations_conflict_and_diverted_attention(self):
        for f, labels, expected in (
                (1, {"eating": .5}, "F03"), (1, {"gaze_off_road": 1}, "F02"),
                (0, {"gaze_off_road": 1, "drinking": .3}, "D03"),
                (0, {"driver_interference": .3, "phone_use": .7}, "E01"),
                (0, {"driver_interference": .3, "possible_shove": .15}, "E03"),
                (3, {"possible_fight": .25}, "E03")):
            r = RiskDecision().evaluate(sample(f=f, labels=labels, zone="passenger_side"))
            self.assertEqual(voice(r), expected)
        r = RiskDecision().evaluate(sample(labels={"driver_interference": .3},
                                           reasons={"driver_interference": ["gaze_diverted_to_intruder"]}))
        self.assertEqual(voice(r), "E01")

    def test_count_distinct_events_and_expiration(self):
        for label, repeats, code in (("smoking", 3, "D05"), ("gaze_off_road", 3, "C05"),
                                     ("driver_interference", 2, "E01")):
            d = RiskDecision()
            for i in range(repeats):
                d.evaluate(sample(i * 2))
                for j in range(5):
                    r = d.evaluate(sample(i * 2 + .1 * (j + 1), labels={label: 1 if code == "C05" else .6},
                                          zone="off_road_other"))
                self.assertEqual(r["risk_level"], 2 if i == repeats - 1 else 1)
            self.assertEqual(voice(r), code)
        d = RiskDecision()
        for t in (0, 30):
            d.evaluate(sample(t))
            r = d.evaluate(sample(t + .1, labels={"driver_interference": .3}))
        self.assertEqual(r["risk_level"], 1)

    def test_partial_observation_does_not_split_an_event(self):
        for label in ("drinking", "eating", "smoking", "driver_interference",
                      "gaze_off_road", "gaze_down", "head_down", "head_turn_left"):
            with self.subTest(label=label):
                d = RiskDecision()
                zone = "off_road_other" if label.startswith("gaze_") else None
                duration = .4 if label == "driver_interference" else 1.1
                for i in range(5):
                    if i % 2:
                        # 仅其他标签可观测，未确认当前动作结束，也不应产生新提醒。
                        r = d.evaluate(sample(i / 10, observed_labels=["yawning", "head_turn_right"]))
                        self.assertFalse(r["active_events"])
                    else:
                        r = d.evaluate(sample(i / 10, labels={label: duration + i / 10}, zone=zone))
                    self.assertEqual(r["risk_level"], 1)
                # 确认动作结束后，再次出现仍须累计独立次数。
                for j in range(1 if label == "driver_interference" else 2):
                    d.evaluate(sample(2 + 2 * j, observed_labels=[label]))
                    r = d.evaluate(sample(3 + 2 * j, labels={label: duration}, zone=zone))
                self.assertEqual(r["risk_level"], 2)

    def test_ignore_unsupported_held_and_stale_cache(self):
        for obs in ({"held_labels": ["phone_use"]}, {"cached": True},
                    {"unsupported_labels": ["phone_use"]}, {"observed_labels": ["yawning"]}):
            r = RiskDecision().evaluate(sample(f=1, labels={"phone_use": 3}, **obs))
            self.assertEqual(r["risk_level"], 1)
        d = RiskDecision()
        d.evaluate(sample(labels={"eating": .6}))
        r = d.evaluate(sample(.1, f=1, labels={"eating": .6}, cached=True))
        self.assertEqual(r["risk_level"], 1)

    def test_stride_does_not_alternate_combined_and_fatigue_prompts(self):
        d = RiskDecision()
        for i in range(10):
            r = d.evaluate(sample(i / 30, f=2, labels={"phone_use": 2}, cached=bool(i % 2)))
            self.assertEqual(r["llm_summary"]["primary_risk"], "fatigue_and_phone")
            self.assertEqual(voice(r), None if i % 2 else "F01")
            self.assertEqual(d.should_send(r["llm_summary"]), i == 0)

    def test_loss_and_degraded_modes(self):
        d = RiskDecision()
        r = d.evaluate(sample(f=2, state="unavailable"))
        self.assertEqual((r["llm_summary"]["quality"], r["risk_level"]), ("fatigue_only", 2))
        r = d.evaluate(sample(.5, f=-1, state="unavailable"))
        self.assertEqual((r["risk_level"], voice(r)), (2, None))
        r = d.evaluate(sample(2, f=-1, state="unavailable"))
        self.assertIsNone(r["risk_level"])
        self.assertEqual(r["llm_summary"]["quality"], "unavailable")
        r = d.evaluate(sample(3, f=-1, labels={"phone_call": 1}))
        self.assertEqual((r["llm_summary"]["quality"], voice(r)), ("behavior_only", "B04"))

    def test_recovery_session_and_summary_events(self):
        d = RiskDecision()
        r = d.evaluate(sample(labels={"phone_call": 1}, driver_id=1))
        self.assertTrue(d.should_send(r["llm_summary"]))
        self.assertFalse(d.should_send(r["llm_summary"]))
        for i in range(1, 153):
            r = d.evaluate(sample(i / 10))
            self.assertEqual(r["risk_level"], 2 if i < 51 else 1 if i < 152 else 0)
            self.assertIsNone(voice(r))
        d.evaluate(sample(16, f=3))
        r = d.evaluate(sample(17, driver_id=2))
        self.assertTrue(r["session_changed"])
        self.assertEqual(r["risk_level"], 0)

    def test_consecutive_played_alerts_notify_once_each(self):
        d = RiskDecision()
        summary = d.evaluate(sample(f=2))["llm_summary"]
        d.should_send(summary)
        for code in ("A05", "B01"):
            summary["voice"] = {"source": "local", "id": code, "status": "played"}
            self.assertTrue(d.should_send(summary))
            self.assertFalse(d.should_send(summary))

    def test_pipeline_fusion_voice_and_reset(self):
        params = load_params()
        # This fixture sends None in place of a frame. Keep it independent of local driver data.
        params["identity"] = {"enabled": False}
        params["storage"] = {"enabled": False}
        with (patch("pipeline.HeadTracker") as head, patch("perception.eye_tracker.EyeTracker") as eye,
              patch("perception.behavior_tracker.BehaviorTracker") as behavior,
              patch("interaction.VoiceManager") as manager, SmartDMSPipeline(params) as pipe):
            head.return_value.run.return_value = {"detected": True}
            eye.return_value.run.return_value = {"eyes_closed": True}
            behavior.return_value.run.return_value = []
            behavior.return_value.last_observation = {"state": "observed"}
            manager.return_value.sync_risk.return_value = None
            for i in range(21):
                s = pipe.process_frame(None, i, i / 10)
            self.assertEqual((s["fatigue"]["fatigue_level"], s["risk_level"], voice(s)), (3, 2, "A05"))
            self.assertEqual(manager.return_value.sync_risk.call_count, 21)
            self.assertTrue(s["llm_due"])
            pipe.reset()
            manager.return_value.reset.assert_called_once()
            self.assertEqual(pipe.process_frame(None, 21, 2.1)["risk_level"], 0)
        manager.return_value.close.assert_called_once()

    def test_failed_inference_does_not_reuse_normal_observation(self):
        params = {"behavior_tracker": {"enabled": True}, "decision": load_params()["decision"]}
        with (patch("perception.behavior_tracker.BehaviorTracker") as behavior,
              SmartDMSPipeline(params) as pipe):
            behavior.return_value.last_observation = {"state": "observed"}
            behavior.return_value.run.side_effect = [[], RuntimeError("backend failed"), RuntimeError("still offline")]
            self.assertEqual(pipe.process_frame(None, 0, 0)["risk_level"], 0)
            with patch("pipeline.logger.exception"):
                s = pipe.process_frame(None, 1, 0.1)
                self.assertEqual(s["llm_summary"]["quality"], "unavailable")
                self.assertIsNone(pipe.process_frame(None, 2, 2)["risk_level"])


if __name__ == "__main__":
    unittest.main()
