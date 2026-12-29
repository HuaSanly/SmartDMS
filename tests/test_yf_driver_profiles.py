"""Verify profile changes, older stored profiles and identity-specific loading."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from identity import DriverProfile, SQLiteIdentityRepository
from identity.contracts import Calibration
from identity.enrollment import Enrollment
from identity.model import TEMPLATE_ID
from identity.service import IdentityService
from personalization.context import build_context
from personalization.driver_data import DriverData
from personalization.yf_session import YfDriverSession
from pipeline import SmartDMSPipeline
from tests.yf_driver_profile_demo import DRIVERS, SyntheticEncoder, run, synthetic_eye_landmarks


class DriverProfileSettingsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.db = self.directory / "drivers.sqlite3"
        self.repo = SQLiteIdentityRepository(self.db)
        self.template = np.eye(1, 128, dtype=np.float32)[0]

    def test_existing_profile_can_be_updated_without_enrolling_again(self):
        prior = DriverProfile("legacy", name="Existing", extra_params={"team_field": "keep"})
        self.repo.register(prior, TEMPLATE_ID, [self.template])
        with closing(sqlite3.connect(self.db)) as db, db:
            text, = db.execute("SELECT profile_json FROM identity_profiles").fetchone()
            legacy = json.loads(text)
            legacy.update(seat_position_pct=None, cabin_temperature_c=None)
            db.execute("UPDATE identity_profiles SET profile_json=?", (json.dumps(legacy),))
        self.assertIsNone(self.repo.get_profile("legacy").seat_position_pct)
        saved = self.repo.update_settings("legacy", DRIVERS["test-A"], calibration_source="synthetic")
        self.assertEqual((saved.name, saved.extra_params), (prior.name, prior.extra_params))
        self.repo.update_settings("legacy", {"cabin_temperature_c": 24.0, "voice_style": None})
        with closing(sqlite3.connect(self.db)) as db:
            payload = json.loads(db.execute("SELECT profile_json FROM identity_profiles").fetchone()[0])
        self.assertEqual(set(payload), {"user_id", "name", "voice_style", "calibration", "extra_params"})
        self.assertEqual(payload["extra_params"]["seat_position_pct"], 35)
        self.assertEqual(payload["extra_params"]["cabin_temperature_c"], 24.0)
        self.assertEqual(payload["extra_params"]["team_field"], "keep")
        reopened = SQLiteIdentityRepository(self.db)
        profile, embedding = reopened.gallery(TEMPLATE_ID)[0]
        self.assertEqual(profile.calibration.ear_base, .218)
        self.assertEqual(profile.calibration.blink_rate_base, 14)
        self.assertEqual(profile.seat_position_pct, 35)
        self.assertEqual(profile.cabin_temperature_c, 24.0)
        self.assertIsNone(profile.voice_style)
        np.testing.assert_array_equal(embedding, self.template)

    def test_enrollment_saves_only_after_confirmation(self):
        service = IdentityService(SyntheticEncoder(), self.repo)
        draft = Enrollment(service)
        draft.capture(self.template)
        head = {"detected": True, "euler_angles": {"pitch": 3, "yaw": -2, "roll": 0}}
        eyes = {"eyes_closed": False, "ear_avg": .31}
        for i in range(21):
            progress = draft.observe(self.template, i / 4, head, {**eyes, "eyes_closed": i == 7})
        self.assertEqual(progress, 1)
        self.assertFalse(self.repo.gallery(TEMPLATE_ID))
        with self.assertRaises(ValueError):
            draft.save("驾驶员", "calm", True, seat=101)
        self.assertFalse(self.repo.gallery(TEMPLATE_ID))
        profile = draft.save("驾驶员", "calm", False, seat=35, temperature=23.5)
        self.assertEqual(profile, service.recognize(self.template).profile)
        self.assertEqual(profile.calibration.ear_base, .31)
        self.assertEqual(profile.calibration.pitch_base, 3)
        self.assertIsNone(profile.calibration.blink_rate_base)
        self.assertFalse(profile.extra_params["post_alert_assist"])
        with self.assertRaises(ValueError):
            Enrollment(service).capture(self.template)

    def test_enrollment_rejects_driver_switch_and_allows_skipping_calibration(self):
        draft = Enrollment(IdentityService(SyntheticEncoder(), self.repo))
        other = np.eye(2, 128, dtype=np.float32)[1]
        draft.capture(self.template)
        with self.assertRaises(ValueError):
            draft.observe(other, 0, {}, {})
        with self.assertRaises(ValueError):
            draft.save("", "neutral", True)
        self.assertFalse(self.repo.gallery(TEMPLATE_ID))
        draft.capture(other)
        profile = draft.save("", "neutral", True)
        self.assertEqual(profile.calibration, Calibration())
        self.assertIsNone(profile.name)

    def test_approved_geometry_learning_and_recalibration(self):
        profile = DriverProfile("A", calibration=Calibration(ear_base=.31, pitch_base=3, yaw_base=0,
                                                             source="perception"),
                                extra_params={"learn_baseline": True})
        self.repo.register(profile, TEMPLATE_ID, [self.template])
        service = IdentityService(SyntheticEncoder(), self.repo)
        session = YfDriverSession(self.directory, service.recognize, gallery_key=str(self.repo.path))
        manager = DriverData(self.repo, session.memory.store.path, self.directory)
        for i in range(25):
            now = 40 + i / 4
            _, current = session.identify(self.template, now)
            state = {"frame_id": i, "timestamp": now, "profile": current, "risk_level": 0,
                     "head": {"detected": True, "euler_angles": {"pitch": 3, "yaw": 0, "roll": 0}},
                     "eye_gaze": {"ear_avg": .32, "mar": .15, "blink_rate": 14, "perclos": .04,
                                  "gaze_target": "road_ahead", "gaze_valid": True, "gaze_confidence": .9,
                                  "eyes_closed": False},
                     "fatigue": {"fatigue_level": 0, "quality": {"data_valid": True, "detection_mode": "full",
                                                                 "valid_observation_sec": 30}},
                     "llm_summary": {"quality": "full"}, "behavior_observation": {"state": "observed"},
                     "behaviors": []}
            session.record_frame(state, None)
        self.assertEqual(current["blink_rate_base"], 14)
        self.assertEqual(current["ear_base"], .31)
        with self.assertRaises(ValueError):
            manager.delete("A")
        with self.assertRaises(ValueError):
            manager.recalibrate(profile, Calibration())
        self.assertIsNotNone(session.memory.store.load_baseline("A", "perception"))
        session.close()
        session.report()
        new = Calibration(ear_base=.28, pitch_base=1, yaw_base=0, source="perception")
        updated = manager.recalibrate(profile, new)
        self.assertIsNone(session.memory.store.load_baseline("A", "perception"))
        self.assertEqual(service.recognize(self.template).profile.calibration, new)
        manager.save(updated, "新昵称", "calm", False, None, None)
        second = self.directory / "next"
        second.mkdir()
        session = YfDriverSession(second, service.recognize, gallery_key=str(self.repo.path),
                                  memory_db=manager.memory)
        for i in range(25):
            now = 100 + i / 4
            _, current = session.identify(self.template, now)
            session.record_frame({**state, "timestamp": now, "frame_id": i, "profile": current}, None)
        session.close()
        self.assertIsNone(session.memory.store.load_baseline("A", "perception"))
        self.assertEqual(current["ear_base"], .28)

    def test_calibration_handoff_rechecks_identity_and_applies_new_baseline(self):
        import main
        from ui.enrollment import EnrollmentView

        profile = DriverProfile("A", voice_style="calm", extra_params={"learn_baseline": True})
        self.repo.register(profile, TEMPLATE_ID, [self.template])
        other = np.eye(2, 128, dtype=np.float32)[1]
        self.repo.register(DriverProfile("B"), TEMPLATE_ID, [other])
        params = {"camera": {"enabled": True, "source": 0},
                  "identity": {"enabled": True, "database_path": str(self.db), "model_dir": "models"},
                  "head_tracker": {"enabled": True}, "eye_tracker": {"enabled": True, "gaze_enabled": False},
                  "decision": {"enabled": True, "risk": {"enabled": True}},
                  "storage": {"enabled": True, "report_dir": str(self.directory / "reports")}}
        draft = Enrollment(IdentityService(SyntheticEncoder(), self.repo))
        draft.capture(self.template, existing=True)
        head = {"detected": True, "euler_angles": {"pitch": 6, "yaw": -2, "roll": 0}}
        for i in range(21):
            draft.observe(self.template, i / 4, head, {"eyes_closed": False, "ear_avg": .218})
        view = Mock()
        view.calibrate_only = True
        view.profile, view.enrollment = profile, draft
        view.data = DriverData(self.repo, self.directory / "memory.sqlite3", self.directory)
        view.is_parked = Mock(return_value=True)
        states = []
        process = SmartDMSPipeline.process_frame

        def observe(pipeline, *args, **kwargs):
            state = process(pipeline, *args, **kwargs)
            states.append(state)
            return state

        with patch("main.load_params", return_value=params), patch("main.CameraCapture") as camera, \
                patch("ui.enrollment.run_enrollment") as setup, patch("pipeline.HeadTracker") as tracker, \
                patch("personalization.yf_session.FaceEncoder", return_value=SyntheticEncoder()), \
                patch.object(SmartDMSPipeline, "process_frame", observe):
            setup.return_value = None
            self.assertEqual(main.main(["--calibrate"]), 0)
            camera.assert_not_called()
            EnrollmentView.save(view)
            view.finish.assert_called_once_with("monitor")
            setup.return_value = "monitor"
            probe = {**head, "landmarks_2d": synthetic_eye_landmarks()}
            closed = {"detected": True, "landmarks_2d": synthetic_eye_landmarks() * [1, .5],
                      "euler_angles": {"pitch": 24, "yaw": 0, "roll": 0}}
            tracker.return_value.run.side_effect = [probe] * 3 + [closed] * 24
            cam = camera.return_value.__enter__.return_value
            cam.is_live_camera = True
            packets = [(1, .1, other), (2, .2, self.template), (3, .3, self.template)]
            packets.extend((i, i / 10, self.template if i < 15 else other) for i in range(4, 28))
            cam.read.side_effect = [*packets, None]
            self.assertEqual(main.main(["--calibrate"]), 0)
        self.assertEqual(self.repo.get_profile("A").extra_params, profile.extra_params)
        self.assertEqual(self.repo.get_profile("A").voice_style, "calm")
        self.assertEqual(states[0]["profile"]["user_id"], "B")
        self.assertIsNone(states[1]["profile"])
        self.assertEqual(states[2]["profile"]["user_id"], "A")
        self.assertEqual(states[2]["profile"]["pitch_base"], 6)
        self.assertEqual(states[2]["profile"]["yaw_base"], -2)
        self.assertEqual([s["eye_gaze"]["eyes_closed"] for s in states[:3]], [True, True, False])
        self.assertEqual(states[2]["fatigue"]["quality"]["valid_observation_sec"], 0)
        # The same 24° pitch is 18° relative to A and 24° for uncalibrated B.
        self.assertEqual(states[13]["fatigue"]["metrics"]["down_closed_sec"], 0)
        self.assertEqual(states[15]["fatigue"]["metrics"]["current_eye_closure_sec"], 0)
        self.assertIn("down_closed", states[-1]["fatigue"]["reasons"])

    def test_invalid_patch_preserves_entire_profile(self):
        profile = DriverProfile("driver", voice_style="warm")
        self.repo.register(profile, TEMPLATE_ID, [self.template])
        bad_patches = (
            {"seat_position_pct": -1, "voice_style": "calm"},
            {"cabin_temperature_c": float("nan")}, {"ear_base": 0},
            {"blink_rate_base": False}, {"voice_style": "  "},
            {"unexpected": 12}, {"ear_base": .23},
        )
        for patch in bad_patches:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.repo.update_settings("driver", patch)
        self.assertEqual(self.repo.get_profile("driver"), profile)
        with self.assertRaises(KeyError):
            self.repo.update_settings("unknown", {"seat_position_pct": 60})
        self.assertIsNone(self.repo.get_profile("unknown"))

    def test_provenance_is_preserved_and_only_matching_sources_enter_context(self):
        profile = DriverProfile("driver", calibration=Calibration(pitch_base=2.0, source="synthetic"))
        self.repo.register(profile, TEMPLATE_ID, [self.template])
        with self.assertRaises(ValueError):
            self.repo.update_settings("driver", {"ear_base": .27}, calibration_source="perception")
        self.repo.update_settings("driver", {"ear_base": .27, "seat_position_pct": 42})
        service = IdentityService(SyntheticEncoder(), self.repo)
        trip = self.directory / "trip"
        trip.mkdir()
        session = YfDriverSession(trip, service.recognize, source="perception")
        try:
            with SmartDMSPipeline({}, driver_session=session) as pipeline:
                state = pipeline.process_frame(self.template, 1, 1)
                self.assertIsNone(state["profile"]["ear_base"])
                self.assertEqual(state["profile"]["seat_position_pct"], 42)
                self.assertIsNone(build_context(session.memory)["baseline"])
        finally:
            session.close()

    def test_configured_pipeline_loads_driver_and_closes_owned_trip(self):
        self.repo.register(DriverProfile("A"), TEMPLATE_ID, [self.template])
        params = {"identity": {"enabled": True, "database_path": str(self.db), "model_dir": "models"},
                  "storage": {"enabled": True, "report_dir": str(self.directory / "reports")}}
        with patch("personalization.yf_session.FaceEncoder", return_value=SyntheticEncoder()):
            with SmartDMSPipeline(params) as pipeline:
                state = pipeline.process_frame(self.template, 1, 1)
                self.assertEqual(state["profile"]["user_id"], "A")
                session = pipeline.driver_session
            report = json.loads((session.directory / "trip_report.json").read_text())
            self.assertEqual(report["profile_frames"], {"A": 1})
            self.assertEqual(session.memory.store.driver_history(
                "A", "perception", gallery_key=str(self.repo.path))[0]["trip_id"], report["trip_id"])
            pipeline.close()
        params["storage"]["enabled"] = False
        with patch("identity.FaceEncoder", return_value=SyntheticEncoder()):
            with SmartDMSPipeline(params) as pipeline:
                self.assertIsNone(pipeline.driver_session)
                self.assertEqual(pipeline.process_frame(self.template, 1, 1)["profile"]["user_id"], "A")

    def test_public_pipeline_switch_and_context_privacy(self):
        result = run(self.directory / "demo")
        frames = result["frames"]
        self.assertEqual([row["user_id"] for row in frames], ["test-A", None, "test-B", None, None, "test-A"])
        self.assertEqual(frames[3]["match_status"], "low_similarity")
        self.assertEqual([row["same_ear_probe_closed"] for row in frames], [False, None, True, None, None, False])
        for row in frames:
            if row["user_id"] is None:
                self.assertIsNone(row["settings"])
                self.assertIsNone(row["context_baseline"])
            else:
                expected = DRIVERS[row["user_id"]]
                self.assertEqual(row["settings"], expected)
                self.assertEqual(row["calibration_source"], "synthetic")
                self.assertEqual(row["context_baseline"]["values"],
                                 {key: expected[key] for key in ("ear_base", "blink_rate_base")})
        self.assertEqual([row["user_id"] for row in result["sessions"]],
                         ["test-A", None, "test-B", None, "test-A"])
        self.assertTrue(all(row["ended_at"] is not None for row in result["sessions"]))


if __name__ == "__main__":
    unittest.main()
