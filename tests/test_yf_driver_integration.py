"""Exercise the real yf RiskDecision and VoiceManager with controlled observations."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest

from decision import RiskDecision
from identity import DriverProfile
from identity.service import IdentityResult
from interaction import VoiceManager
from interaction.deepseek import DeepSeekAnswers
from personalization.yf_session import YfDriverSession


class LocalLibrary:
    def resolve_clip(self, voice_id, _user):
        return "fixture", voice_id, voice_id.encode("ascii")


class RecordingPlayer:
    def __init__(self):
        self.calls = []
        self.started = Event()

    def play(self, audio, cancel):
        if not cancel.is_set():
            self.calls.append(audio.decode("ascii"))
            self.started.set()

    def close(self):
        pass


class YfIntegrationTests(unittest.TestCase):
    def test_episode_survives_escalation_and_dropout_and_completes_once(self):
        with TemporaryDirectory() as directory:
            now = [0.0]
            player = RecordingPlayer()
            manager = VoiceManager({"dialogue": {"enabled": False}}, player=player,
                                   library=LocalLibrary(), clock=lambda: now[0])
            decision = RiskDecision()
            profile = DriverProfile("fixture-A")
            integration = YfDriverSession(directory, lambda _: IdentityResult("matched", profile, (), 1, 0),
                                          source="synthetic")
            states = []

            def step(at, *, fatigue=0, phone=False, unavailable=False):
                now[0] = at
                phase, current = integration.identify(None, at)
                state = {
                    "timestamp": at, "frame_id": len(states)+1, "phase": phase, "profile": current,
                    "fatigue": None if unavailable else {"fatigue_level": fatigue, "quality": {"data_valid": True}},
                    "behaviors": [{"label": "phone_use", "duration_sec": .8}] if phone else [],
                    "behavior_observation": {"state": "unavailable" if unavailable else "observed"},
                }
                result = decision.evaluate(state)
                state.update(result)
                integration.prepare_event(state, result)
                receipt = manager.sync_risk(state, current["user_id"])
                integration.record_frame(state, receipt)
                states.append(state)
                return state

            try:
                step(0)
                warning = step(.25, fatigue=1)
                self.assertEqual(1, warning["risk_level"])
                self.assertIsNone(warning["active_events"][0]["voice_id"])
                # Keep the same primary fatigue type on escalation; phones would open a combined risk.
                danger = step(.5, fatigue=2)
                self.assertEqual(2, danger["risk_level"])
                self.assertEqual(warning["active_events"][0]["archive_event_id"],
                                 danger["active_events"][0]["archive_event_id"])
                self.assertTrue(player.started.wait(2))
                deadline = monotonic() + 2
                while monotonic() < deadline and (manager.get_playback_status() or {}).get("status") != "played":
                    sleep(.01)
                step(.75, fatigue=2)
                step(1, unavailable=True)
                self.assertIsNotNone(integration.active)
                step(1.25, fatigue=2)
                for index in range(6, 74):
                    step(index * .25)
                self.assertIsNone(integration.active)
            finally:
                manager.close()
                integration.close()
            report = integration.report(playback="VoiceManager + controlled player")
            self.assertEqual(1, report["unique_detected_events"])
            self.assertEqual({2: 1}, report["events_by_peak_level"])
            self.assertEqual("decision_recovered", report["episodes"][0]["end_reason"])
            self.assertEqual(1, len(player.calls))
            self.assertEqual(1, len(report["voice_receipts"]))
            self.assertEqual(report["episodes"][0]["event_id"], report["voice_receipts"][0]["event_id"])
            with closing(sqlite3.connect(Path(directory) / "trip.sqlite3")) as db:
                self.assertEqual(1, db.execute("SELECT COUNT(*) FROM memory_episodes WHERE kind='warning'").fetchone()[0])

    def test_missing_decision_preserves_local_report(self):
        class FailingCloud:
            def complete(self, *_args, **_kwargs):
                raise AssertionError("Unknown risk must not make a request")

        with TemporaryDirectory() as directory:
            subject = DriverProfile("fixture-A")
            driver = YfDriverSession(directory, lambda _: IdentityResult(
                "matched", subject, (), 1, 0), source="synthetic", cloud=DeepSeekAnswers(FailingCloud()))
            try:
                phase, profile = driver.identify(None, 0)
                state = {"timestamp": 0, "frame_id": 1, "phase": phase, "profile": profile,
                         "risk_level": 0, "active_events": []}
                driver.prepare_event(state, None)
                driver.record_frame(state, None)
                self.assertIsNone(state["risk_level"])
                answer = driver.answer("我现在是什么状态？")
            finally:
                driver.close()
            report = driver.report((answer,))
            self.assertIsNone(driver.preview_report(subject.user_id))
            self.assertEqual({"unknown": 1}, report["risk_frames"])
            self.assertEqual("local", answer["source"])
            self.assertNotIn("deepseek_summary", report)
            self.assertTrue((Path(directory) / "trip_report.md").is_file())

    def test_confirmed_new_driver_isolates_old_events(self):
        with TemporaryDirectory() as directory:
            matches = iter(["A", "B", "B"])
            driver = YfDriverSession(directory, lambda _: IdentityResult(
                "matched", DriverProfile(next(matches)), (), 1, 0), source="synthetic")
            decision = RiskDecision()
            event_ids = []
            try:
                for index in range(3):
                    ts = index * .25
                    phase, profile = driver.identify(None, ts)
                    state = {
                        "timestamp": ts, "frame_id": index+1, "phase": phase, "profile": profile,
                        "fatigue": {"fatigue_level": 2, "quality": {"data_valid": True}},
                        "behaviors": [], "behavior_observation": {"state": "observed"},
                    }
                    result = decision.evaluate(state)
                    state.update(result)
                    driver.prepare_event(state, result)
                    driver.record_frame(state, None)
                    event_ids.append(state["active_events"][0]["archive_event_id"])
                self.assertEqual(3, len(set(event_ids)))
                self.assertEqual("B", driver.memory.session.user_id)
                self.assertNotIn("fixture", driver.answer("看看我的驾驶历史")["text"])
            finally:
                driver.close()
            report = driver.report()
            self.assertEqual(["identity_or_stream_changed", "identity_or_stream_changed", "trip_ended"],
                             [item["end_reason"] for item in report["episodes"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
