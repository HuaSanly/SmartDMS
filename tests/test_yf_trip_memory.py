"""Exercise SQLite history across independent Python processes using controlled dialogue."""
import json
from pathlib import Path
import sqlite3
import subprocess
from contextlib import closing
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest

import httpx

from identity.contracts import HistoricalEvent
from personalization.repository import Episode, MemoryStore
from tests.test_yf_live_dialogue import LiveDialogueFixture

QUESTION = "我上次开车为什么被提醒？"


class PhoneFixture:
    last_observation = {"state": "observed"}

    def run(self, frame, head):
        return [{"label": "phone_use", "duration_sec": 2.0}]


class TripFixture(LiveDialogueFixture):
    def finish_alert(self, driver):
        self.assertEqual(self.player.starts.get(timeout=3), b"warning")
        self.player.release.set()
        deadline = monotonic() + 2
        while monotonic() < deadline:
            if (self.manager.get_playback_status() or {}).get("status") == "played":
                self.step(driver=driver)
                return
            sleep(.005)
        self.fail("No completed reminder")

    def record(self):
        self.assertTrue(self.session.authorize_questions("test-A"))
        self.eye.closed = True
        self.assertEqual(self.step(17)["risk_level"], 2)
        self.finish_alert(0)
        self.eye.closed = False
        self.step(65, driver=1)
        self.pipeline.params["behavior_tracker"] = {"enabled": True}
        self.pipeline.behavior_tracker = PhoneFixture()
        self.manager.library.resolve_clip = lambda code, user: ("fixture", code, b"warning")
        self.assertEqual(self.step(driver=1)["risk_level"], 2)
        self.finish_alert(1)
        self.pipeline.close()
        self.session.close()
        report = self.session.report()
        self.assertEqual(len(report["voice_receipts"]), 2)
        return {"receipts": [row["voice_id"] for row in report["voice_receipts"]],
                "last_time": report["episodes"][-1]["opened_at"]}

    def query(self):
        self.assertIn("持续闭眼", self.spoken("上次开车我哪里做错了？"))
        a = self.spoken(QUESTION)
        self.assertIn("持续闭眼", a)
        self.assertFalse(self.requests)
        self.assertIsNone(self.step(driver=2)["profile"])
        self.wait("IDLE")
        anonymous = self.spoken(QUESTION)
        self.assertIn("尚未确认", anonymous)
        self.assertNotIn("疲劳", anonymous)
        self.step(65, driver=1)
        self.wait("IDLE")
        b = self.spoken(QUESTION)
        self.assertIn("使用手机", self.spoken("为什么这里说我违规呢？"))
        self.assertIn("使用手机", b)
        self.assertNotIn("闭眼", b)
        self.assertFalse(self.requests)
        self.assertTrue(self.session.authorize_questions("test-B"))
        self.assertIn("使用手机", self.spoken(QUESTION))
        self.assertEqual(self.requests, [{"intent": "解释上次提醒", "category": "使用手机",
                                          "period": "上次行程", "evidence": "使用手机"}])

        def offline(request):
            self.requests.append("offline")
            raise httpx.ConnectError("offline fixture")

        self.session.cloud.client._transport = httpx.MockTransport(offline)
        self.assertEqual(self.spoken(QUESTION), b)
        self.assertEqual(len(self.requests), 2)
        self.step(65, driver=0)
        self.wait("IDLE")
        self.assertEqual(self.spoken(QUESTION), a)
        self.assertEqual(len(self.requests), 2)
        self.pipeline.close()
        self.session.close()
        report = self.session.report()
        self.assertEqual(report["unique_detected_events"], 0)
        self.assertEqual(self.session.preview_report("test-A").reminders, "0次")
        return {"A": a, "anonymous": anonymous, "B": b, "requests": self.requests,
                "current_events": report["unique_detected_events"]}


def phase(root, name):
    fixture = TripFixture()
    try:
        fixture.start_trip(root / name, memory_db=root / "history.sqlite3", identity_db=root / "drivers.sqlite3")
        result = getattr(fixture, name)()
        (root / (name + ".json")).write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    finally:
        fixture.doCleanups()


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    for name in ("record", "query"):
        subprocess.run([sys.executable, "-m", "tests.test_yf_trip_memory", str(root), name],
                       check=True, timeout=60)
    return [json.loads((root / (name + ".json")).read_text(encoding="utf8")) for name in ("record", "query")]


class TripMemoryTests(unittest.TestCase):
    def test_process_restart(self):
        with TemporaryDirectory() as tmp:
            prior, current = run(Path(tmp) / "demo")
            self.assertGreater(prior["last_time"], 6.5)
            self.assertEqual(current["current_events"], 0)

    def test_legacy_sessions_are_preserved_without_guessing_trip_boundaries(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "old.sqlite3"
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.executescript("""
                    CREATE TABLE memory_sessions(session_id TEXT PRIMARY KEY, user_id TEXT,
                        started_at REAL, ended_at REAL, source TEXT);
                    CREATE TABLE memory_episodes(session_id TEXT, event_id TEXT, episode_key TEXT,
                        kind TEXT, event_type TEXT, level INTEGER, timestamp REAL, metrics_json TEXT);
                    CREATE TABLE memory_baselines(user_id TEXT,source TEXT,revision INTEGER,payload_json TEXT);
                    INSERT INTO memory_sessions VALUES ('old','A',0,10,'synthetic');
                    INSERT INTO memory_episodes VALUES ('old','e','k','warning','fatigue',2,8,'{}');
                """)
            store = MemoryStore(db)
            store.begin_trip()
            session = store.transition(None, "A", 0, "synthetic")
            self.assertIsNone(store.previous_trip_warning(session, "synthetic"))
            with closing(sqlite3.connect(db)) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_episodes").fetchone()[0], 1)

    def test_empty_and_unfinished_trips(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "history.sqlite3"
            first = MemoryStore(db)
            first.begin_trip()
            a = first.transition(None, "A", 50, "synthetic")
            first.record(a, Episode("risk", "detected", HistoricalEvent("observed", a.session_id, "fatigue", 1, 52)))
            first.finish(a, 60)
            first.finish_trip()
            unfinished = MemoryStore(db)
            unfinished.begin_trip()
            pending = unfinished.transition(None, "A", 1, "synthetic")
            for kind in ("detected", "warning"):
                unfinished.record(pending, Episode("risk", kind, HistoricalEvent(
                    kind, pending.session_id, "fatigue", 2, 2)))
            current = MemoryStore(db)
            current.begin_trip()
            b = current.transition(None, "A", 0, "synthetic")
            self.assertEqual(current.previous_trip_warning(b, "synthetic"), {"warning": None})
            self.assertEqual(current.review_events("A", "synthetic", previous=True),
                             [{"type": "fatigue", "level": 1, "evidence": None}])
            self.assertIsNone(current.previous_trip_warning(b, "perception"))
            with self.assertRaises(ValueError):
                MemoryStore(db).begin_trip("other-gallery")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] in ("record", "query"):
        phase(Path(sys.argv[1]), sys.argv[2])
    elif len(sys.argv) == 2:
        print(json.dumps(run(Path(sys.argv[1])), ensure_ascii=False, indent=2))
    else:
        unittest.main()
