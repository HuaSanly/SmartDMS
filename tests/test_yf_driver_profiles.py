"""Verify profile changes, older stored profiles and identity-specific loading."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from identity import DriverProfile, SQLiteIdentityRepository
from identity.contracts import Calibration
from identity.model import TEMPLATE_ID
from identity.service import IdentityService
from personalization.context import build_context
from personalization.yf_session import YfDriverSession
from pipeline import SmartDMSPipeline
from tests.yf_driver_profile_demo import DRIVERS, SyntheticEncoder, run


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
            for key in ("seat_position_pct", "cabin_temperature_c"):
                legacy.pop(key)
            db.execute("UPDATE identity_profiles SET profile_json=?", (json.dumps(legacy),))
        self.assertIsNone(self.repo.get_profile("legacy").seat_position_pct)
        saved = self.repo.update_settings("legacy", DRIVERS["test-A"], calibration_source="synthetic")
        self.assertEqual((saved.name, saved.extra_params), (prior.name, prior.extra_params))
        self.repo.update_settings("legacy", {"cabin_temperature_c": 24.0, "voice_style": None})
        reopened = SQLiteIdentityRepository(self.db)
        profile, embedding = reopened.gallery(TEMPLATE_ID)[0]
        self.assertEqual(profile.calibration.ear_base, .218)
        self.assertEqual(profile.calibration.blink_rate_base, 14)
        self.assertEqual(profile.seat_position_pct, 35)
        self.assertEqual(profile.cabin_temperature_c, 24.0)
        self.assertIsNone(profile.voice_style)
        np.testing.assert_array_equal(embedding, self.template)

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
