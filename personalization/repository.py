"""SQLite sessions, append-only event observations, and learned baseline revisions."""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from identity.contracts import DrivingSession, HistoricalEvent
from .baseline import Baseline

SOURCES = {"synthetic", "perception"}
EPISODE_KINDS = {"detected", "warning", "response"}
TABLES = {"memory_sessions", "memory_episodes", "memory_baselines"}


@dataclass(frozen=True)
class Episode:
    episode_key: str
    kind: str
    event: HistoricalEvent


class MemoryStore:
    """Separate database. Phase 2 enrollment and templates remain untouched."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        with self._connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            tables = {name for (name,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
            if tables and tables != TABLES:
                raise ValueError("Use a separate Phase 3 memory database")
            db.execute("""
                CREATE TABLE IF NOT EXISTS memory_sessions (
                    session_id TEXT PRIMARY KEY, user_id TEXT, started_at REAL NOT NULL,
                    ended_at REAL, source TEXT NOT NULL CHECK(source IN ('synthetic','perception')),
                    CHECK(ended_at IS NULL OR ended_at >= started_at)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS memory_episodes (
                    session_id TEXT NOT NULL REFERENCES memory_sessions(session_id),
                    event_id TEXT NOT NULL, episode_key TEXT NOT NULL, kind TEXT NOT NULL,
                    event_type TEXT NOT NULL, level INTEGER NOT NULL CHECK(level BETWEEN 0 AND 2),
                    timestamp REAL NOT NULL, metrics_json TEXT NOT NULL,
                    PRIMARY KEY(session_id, event_id),
                    CHECK(kind IN ('detected','warning','response'))
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS memory_baselines (
                    user_id TEXT NOT NULL, source TEXT NOT NULL CHECK(source IN ('synthetic','perception')),
                    revision INTEGER NOT NULL CHECK(revision >= 1), payload_json TEXT NOT NULL,
                    PRIMARY KEY(user_id, source, revision)
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS memory_by_driver ON memory_sessions(user_id, source, started_at)")
            db.execute("CREATE INDEX IF NOT EXISTS memory_by_time ON memory_episodes(session_id, timestamp)")

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    @staticmethod
    def _finish(db, session, timestamp):
        changed = db.execute("""
            UPDATE memory_sessions SET ended_at=?
            WHERE session_id=? AND ended_at IS NULL AND started_at<=?
              AND NOT EXISTS(SELECT 1 FROM memory_episodes WHERE session_id=? AND timestamp>?)
        """, (timestamp, session.session_id, timestamp, session.session_id, timestamp))
        if changed.rowcount != 1:
            raise ValueError("Cannot close this session at the requested timestamp")

    def transition(self, previous, user_id, timestamp, source):
        session = DrivingSession(uuid4().hex, user_id, timestamp)
        with self._connection() as db, db:
            if previous:
                self._finish(db, previous, timestamp)
            db.execute("INSERT INTO memory_sessions VALUES (?,?,?,NULL,?)",
                       (session.session_id, user_id, timestamp, source))
        return session

    def finish(self, session, timestamp):
        with self._connection() as db, db:
            self._finish(db, session, timestamp)

    def load_baseline(self, user_id, source):
        if user_id is None:
            return None
        with self._connection() as db:
            row = db.execute("""
                SELECT payload_json FROM memory_baselines WHERE user_id=? AND source=?
                ORDER BY revision DESC LIMIT 1
            """, (user_id, source)).fetchone()
        return None if row is None else Baseline(**json.loads(row[0]))

    def save_baseline(self, session, baseline):
        if session.user_id is None:
            raise ValueError("Anonymous sessions do not learn registered baselines")
        payload = json.dumps(asdict(baseline), allow_nan=False, sort_keys=True)
        with self._connection() as db, db:
            inserted = db.execute("""
                INSERT INTO memory_baselines
                SELECT user_id, source, ?, ? FROM memory_sessions
                WHERE session_id=? AND user_id=? AND source=? AND ended_at IS NULL
                  AND started_at<=?
                  AND (SELECT COALESCE(MAX(revision),0) FROM memory_baselines
                       WHERE user_id=? AND source=?) = ?
            """, (baseline.revision, payload, session.session_id, session.user_id, baseline.source,
                  baseline.updated_at, session.user_id, baseline.source, baseline.revision-1))
        return inserted.rowcount == 1

    def record(self, session, episode: Episode):
        event = episode.event
        if (event.session_id != session.session_id or not event.event_id or not event.event_type
                or not episode.episode_key or episode.kind not in EPISODE_KINDS
                or type(event.level) is not int or event.level not in (0, 1, 2)):
            raise ValueError("Invalid episode or session scope")
        values = (episode.episode_key, episode.kind, event.event_type, event.level, event.timestamp,
                  json.dumps(event.metrics, allow_nan=False, sort_keys=True))
        with self._connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("""
                SELECT episode_key, kind, event_type, level, timestamp, metrics_json
                FROM memory_episodes WHERE session_id=? AND event_id=?
            """, (session.session_id, event.event_id)).fetchone()
            if prior is not None:
                if prior != values:
                    raise ValueError("Event ID reused with different data in the same session")
                return False
            if episode.kind != "detected":
                origin = db.execute("""
                    SELECT 1 FROM memory_episodes
                    WHERE session_id=? AND episode_key=? AND kind='detected'
                      AND event_type=? AND timestamp<=? LIMIT 1
                """, (session.session_id, episode.episode_key, event.event_type, event.timestamp)).fetchone()
                if origin is None:
                    raise ValueError("A warning or response requires an earlier detection in the same episode")
            inserted = db.execute("""
                INSERT INTO memory_episodes
                SELECT session_id, ?, ?, ?, ?, ?, ?, ? FROM memory_sessions
                WHERE session_id=? AND ended_at IS NULL AND started_at<=?
            """, (event.event_id, *values, session.session_id, event.timestamp))
            if inserted.rowcount != 1:
                raise ValueError("Event outside an open session")
        return True

    def sessions(self, session, source, limit=10):
        """Verified users see only their own source; anonymous see their current session."""
        with self._connection() as db:
            rows = db.execute("""
                SELECT s.session_id, s.user_id, s.started_at, s.ended_at
                FROM memory_sessions AS origin JOIN memory_sessions AS s ON s.source=origin.source
                WHERE origin.session_id=? AND origin.source=?
                  AND (s.session_id=origin.session_id OR s.user_id=origin.user_id)
                ORDER BY s.started_at DESC, s.session_id DESC LIMIT ?
            """, (session.session_id, source, limit)).fetchall()
        return [DrivingSession(*row) for row in rows]

    def episodes(self, session, source, *, current, limit=10, as_of=float("inf")):
        scope = ("s.session_id=origin.session_id" if current else
                 "s.user_id=origin.user_id AND s.ended_at<=? AND s.session_id<>origin.session_id")
        params = () if current else (as_of,)
        with self._connection() as db:
            rows = db.execute(f"""
                SELECT e.episode_key, e.kind, e.event_id, e.session_id, e.event_type,
                       e.level, e.timestamp, e.metrics_json
                FROM memory_sessions AS origin
                JOIN memory_sessions AS s ON s.source=origin.source
                JOIN memory_episodes AS e ON e.session_id=s.session_id
                WHERE origin.session_id=? AND origin.source=? AND {scope} AND e.timestamp<=?
                ORDER BY e.timestamp DESC, e.event_id DESC, e.session_id DESC LIMIT ?
            """, (session.session_id, source, *params, as_of, limit)).fetchall()
        return [Episode(key, kind, HistoricalEvent(*attrs, json.loads(metrics)))
                for key, kind, *attrs, metrics in rows]
