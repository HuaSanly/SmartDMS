"""Persist reminder attempts separately from the existing driver memory schema."""

from contextlib import closing
from math import ceil
from pathlib import Path
import sqlite3
from statistics import median


def audit_path(memory_path):
    return memory_path.with_suffix(".delivery.sqlite3")


class TripAudit:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(self.path)) as store, store:
            store.execute("""
                CREATE TABLE attempts (
                    id INTEGER PRIMARY KEY, episode TEXT NOT NULL, session_id TEXT NOT NULL,
                    level INTEGER NOT NULL, requested_sec REAL NOT NULL,
                    submission TEXT NOT NULL, outcome TEXT, route TEXT, reason TEXT,
                    finished_sec REAL, processing_ms REAL
                )
            """)
            store.execute("CREATE TABLE trip_segments (session_id TEXT PRIMARY KEY)")
            store.execute("""
                CREATE TABLE decision_updates (
                    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, at_sec REAL NOT NULL,
                    kind TEXT NOT NULL, event_id TEXT, event_type TEXT, level INTEGER,
                    should_notify INTEGER
                )
            """)

    def segment(self, session_id):
        with closing(sqlite3.connect(self.path)) as store, store:
            store.execute("INSERT INTO trip_segments VALUES (?)", (session_id,))

    def decision_update(self, session_id, at_sec, kind, event=None):
        fields = ((event.episode_id, event.event_type, event.level, event.should_notify)
                  if event is not None else (None, None, None, None))
        with closing(sqlite3.connect(self.path)) as store, store:
            store.execute("""
                INSERT INTO decision_updates (session_id, at_sec, kind, event_id, event_type, level, should_notify)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (session_id, at_sec, kind, *fields))

    def submit(self, episode, session_id, level, requested_sec, submission):
        with closing(sqlite3.connect(self.path)) as store, store:
            return store.execute("""
                INSERT INTO attempts (episode, session_id, level, requested_sec, submission)
                VALUES (?,?,?,?,?)
            """, (episode, session_id, level, requested_sec, submission)).lastrowid

    def finish(self, attempt, outcome, route, reason, finished_sec, processing_ms):
        with closing(sqlite3.connect(self.path)) as store, store:
            cursor = store.execute("""
                UPDATE attempts SET outcome=?, route=?, reason=?, finished_sec=?, processing_ms=?
                WHERE id=? AND outcome IS NULL
            """, (outcome, route, reason, finished_sec, processing_ms, attempt))
            if cursor.rowcount != 1:
                raise ValueError("Delivery attempt is missing or already finalized")


def latency_summary(samples):
    if not samples:
        return {"count": 0, "p50": None, "p95": None}
    values = sorted(samples)
    return {"count": len(values), "p50": round(median(values), 3),
            "p95": round(values[ceil(.95 * len(values)) - 1], 3)}


def delivery_report(memory_path: Path, audit_file: Path):
    with closing(sqlite3.connect(audit_file)) as store:
        store.row_factory = sqlite3.Row
        store.execute("ATTACH DATABASE ? AS memory", (str(memory_path),))
        attempts = [dict(row) for row in store.execute("""
            SELECT a.episode, s.user_id AS driver, a.level, a.requested_sec, a.submission,
                   a.outcome, a.route, a.reason, a.finished_sec, a.processing_ms
            FROM attempts a LEFT JOIN memory.memory_sessions s ON s.session_id=a.session_id
            ORDER BY a.id
        """)]
        first_delays = [row[0] for row in store.execute("""
            SELECT MIN(a.finished_sec) - e.started_sec
            FROM attempts a JOIN (
                SELECT e.episode_key, MIN(e.timestamp) AS started_sec
                FROM memory.memory_episodes e JOIN trip_segments s USING (session_id)
                WHERE e.kind='detected' GROUP BY e.episode_key
            ) e ON a.episode=e.episode_key
            WHERE a.outcome='handed_off' GROUP BY a.episode
        """)]
    return {
        "attempts": attempts,
        "queued_count": sum(row["submission"] == "queued" for row in attempts),
        "handoff_count": sum(row["outcome"] == "handed_off" for row in attempts),
        "fallback_count": sum(row["outcome"] == "handed_off" and
                              row["route"] in ("fallback_tone", "busy_tone") for row in attempts),
        "failed_count": sum(row["outcome"] == "failed" for row in attempts),
        "cancelled_count": sum(row["outcome"] == "cancelled" for row in attempts),
        "delivery_processing_ms": latency_summary([
            row["processing_ms"] for row in attempts if row["processing_ms"] is not None
        ]),
        "first_handoff_delay_sec": latency_summary(first_delays),
    }


def trip_report(path, audit_file=None):
    """Query the entire closed trip after reopening its isolated database."""
    audit_file = audit_file or audit_path(path)
    with closing(sqlite3.connect(audit_file)) as db:
        db.execute("ATTACH DATABASE ? AS memory", (str(path),))
        segments = db.execute("""
            SELECT user_id, started_at, ended_at FROM memory.memory_sessions
            JOIN trip_segments USING (session_id) ORDER BY started_at
        """).fetchall()
        event_count = db.execute("""
            SELECT COUNT(DISTINCT episode_key) FROM memory.memory_episodes
            JOIN trip_segments USING (session_id) WHERE kind='detected'
        """).fetchone()[0]
        handoffs = db.execute("""
            SELECT s.user_id, e.timestamp, e.episode_key
            FROM memory.memory_episodes e JOIN memory.memory_sessions s ON s.session_id=e.session_id
            JOIN trip_segments t ON t.session_id=e.session_id
            WHERE e.kind='warning' ORDER BY e.timestamp
        """).fetchall()
        risk_counts = dict(db.execute("""
            SELECT peak_level, COUNT(*) FROM (
                SELECT MAX(level) AS peak_level FROM memory.memory_episodes JOIN trip_segments USING (session_id)
                WHERE kind='detected' GROUP BY episode_key
            ) GROUP BY peak_level
        """))
        responses = db.execute("""SELECT COUNT(*) FROM memory.memory_episodes
                               JOIN trip_segments USING (session_id) WHERE kind='response'""").fetchone()[0]
        db.row_factory = sqlite3.Row
        has_decision_updates = db.execute("SELECT 1 FROM sqlite_master WHERE name='decision_updates'").fetchone()
        decision_updates = [dict(row) for row in db.execute("""
            SELECT at_sec, kind, event_id, event_type, level, should_notify
            FROM decision_updates ORDER BY id
        """)] if has_decision_updates else []
        for item in decision_updates:
            if item["should_notify"] is not None:
                item["should_notify"] = bool(item["should_notify"])
    return {
        "segments": [
            {"driver": driver, "start_sec": start, "end_sec": end}
            for driver, start, end in segments
        ],
        "unique_detected_events": event_count,
        "events_by_peak_level": risk_counts,
        "warning_handoffs": [
            {"driver": driver, "time_sec": timestamp, "episode": episode}
            for driver, timestamp, episode in handoffs
        ],
        "observed_response_count": responses,
        "delivery": delivery_report(path, audit_file),
        "decision_updates": decision_updates,
    }
