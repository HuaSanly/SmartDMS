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
TRIP_TABLES = TABLES | {"memory_trips"}


@dataclass(frozen=True)
class Episode:
    episode_key: str
    kind: str
    event: HistoricalEvent


class MemoryStore:
    """Separate database. Phase 2 enrollment and templates remain untouched."""

    def __init__(self, path: str | Path, *, read_only=False):
        self.path = Path(path).resolve()
        self.trip_id = None
        self.read_only = read_only
        if read_only:
            return
        with self._connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            tables = {name for (name,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
            if tables and tables not in (TABLES, TRIP_TABLES):
                raise ValueError("Use a separate Phase 3 memory database")
            db.execute("""
                CREATE TABLE IF NOT EXISTS memory_trips (
                    trip_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    gallery_key TEXT,
                    completed INTEGER NOT NULL DEFAULT 0 CHECK(completed IN (0,1))
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS memory_sessions (
                    session_id TEXT PRIMARY KEY, user_id TEXT, started_at REAL NOT NULL,
                    trip_id INTEGER REFERENCES memory_trips(trip_id),
                    ended_at REAL, source TEXT NOT NULL CHECK(source IN ('synthetic','perception')),
                    CHECK(ended_at IS NULL OR ended_at >= started_at)
                )
            """)
            if "report_dir" not in {row[1] for row in db.execute("PRAGMA table_info(memory_trips)")}:
                db.execute("ALTER TABLE memory_trips ADD COLUMN report_dir TEXT")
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
            columns = {row[1] for row in db.execute("PRAGMA table_info(memory_sessions)")}
            if "trip_id" not in columns:
                # Older files have no reliable trip boundaries. Preserve their original sessions.
                db.execute("ALTER TABLE memory_sessions ADD COLUMN trip_id INTEGER REFERENCES memory_trips(trip_id)")
            db.execute("CREATE INDEX IF NOT EXISTS memory_by_trip ON memory_sessions(user_id, source, trip_id)")
            db.execute("CREATE INDEX IF NOT EXISTS memory_by_driver ON memory_sessions(user_id, source, started_at)")
            db.execute("CREATE INDEX IF NOT EXISTS memory_by_time ON memory_episodes(session_id, timestamp)")

    def begin_trip(self, gallery_key=None, *, report_dir=None):
        if self.trip_id is not None:
            raise ValueError("This store already has a trip")
        with self._connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT gallery_key FROM memory_trips LIMIT 1").fetchone()
            if existing and existing[0] != gallery_key:
                raise ValueError("Memory database belongs to a different identity gallery")
            self.trip_id = db.execute("INSERT INTO memory_trips(gallery_key,report_dir) VALUES (?,?)",
                                      (gallery_key, report_dir)).lastrowid

    def finish_trip(self):
        with self._connection() as db, db:
            changed = db.execute("""
                UPDATE memory_trips SET completed=1 WHERE trip_id=? AND completed=0
                  AND NOT EXISTS (SELECT 1 FROM memory_sessions WHERE trip_id=? AND ended_at IS NULL)
            """, (self.trip_id, self.trip_id))
            if changed.rowcount != 1:
                raise ValueError("Trip has open sessions or is already closed")

    def driver_history(self, user_id, source, *, gallery_key, limit=20):
        """List completed trips with verified segments for one driver, never anonymous segments."""
        if not user_id or source not in SOURCES or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid history request")
        with self._connection() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""
                WITH owned AS (
                    SELECT s.trip_id, s.session_id, s.ended_at-s.started_at AS duration
                    FROM memory_sessions AS s JOIN memory_trips AS t ON t.trip_id=s.trip_id
                    WHERE s.user_id=? AND s.source=? AND t.gallery_key IS ? AND t.completed=1
                      AND s.ended_at IS NOT NULL
                ), counts AS (
                    SELECT session_id, COUNT(DISTINCT CASE WHEN kind='detected' THEN episode_key END) AS events,
                           SUM(CASE WHEN kind='warning' THEN 1 ELSE 0 END) AS reminders
                    FROM memory_episodes GROUP BY session_id
                )
                SELECT o.trip_id, SUM(o.duration) AS duration_sec, COUNT(*) AS segments,
                       COALESCE(SUM(c.events),0) AS events, COALESCE(SUM(c.reminders),0) AS reminders
                FROM owned AS o LEFT JOIN counts AS c ON c.session_id=o.session_id
                GROUP BY o.trip_id ORDER BY o.trip_id DESC LIMIT ?
            """, (user_id, source, gallery_key, limit)).fetchall()
        return [dict(row) for row in rows]

    def select_completed_trip(self, trip_id, user_id, source, gallery_key):
        if not self.read_only or type(trip_id) is not int or trip_id <= 0 or source not in SOURCES:
            raise ValueError("无效的历史行程")
        with self._connection() as db:
            row = db.execute("""
                SELECT 1 FROM memory_sessions AS s
                JOIN memory_trips AS t ON t.trip_id=s.trip_id
                WHERE t.trip_id=? AND t.completed=1 AND t.gallery_key=? AND s.user_id=?
                  AND s.source=? AND s.ended_at IS NOT NULL
                ORDER BY s.ended_at DESC LIMIT 1
            """, (trip_id, gallery_key, user_id, source)).fetchone()
        if row is None:
            raise ValueError("该身份库和驾驶员没有对应的已结束行程")
        self.trip_id = trip_id

    def review_events(self, user_id, source, *, previous=False, numbered=False):
        """One observation per episode, scoped to the driver's current or last completed trip."""
        if not user_id or self.trip_id is None:
            return None
        with self._connection() as db, db:
            db.execute("BEGIN")
            trip = self.trip_id
            if previous:
                trip, = db.execute("""
                    SELECT MAX(s.trip_id) FROM memory_sessions AS s
                    JOIN memory_trips AS t ON t.trip_id=s.trip_id
                    WHERE s.user_id=? AND s.source=? AND s.trip_id<? AND t.completed=1
                      AND s.ended_at IS NOT NULL
                """, (user_id, source, trip)).fetchone()
                if trip is None:
                    return None
            rows = db.execute("""
                WITH numbered_events AS (
                    SELECT e.episode_key, ROW_NUMBER() OVER (ORDER BY MIN(e.timestamp), e.episode_key) AS ordinal
                    FROM memory_episodes AS e JOIN memory_sessions AS s ON s.session_id=e.session_id
                    WHERE s.trip_id=? AND s.source=? AND e.kind='detected'
                    GROUP BY e.episode_key
                )
                SELECT e.episode_key, e.event_type, e.level, e.metrics_json, n.ordinal
                FROM memory_episodes AS e JOIN memory_sessions AS s ON s.session_id=e.session_id
                JOIN numbered_events AS n ON n.episode_key=e.episode_key
                WHERE s.trip_id=? AND s.user_id=? AND s.source=? AND e.kind='detected'
                ORDER BY n.ordinal ASC, e.level DESC, e.rowid ASC
            """, (trip, source, trip, user_id, source)).fetchall()
        events = {}
        for key, category, level, metrics, ordinal in rows:
            if key in events and events[key]["level"] >= level:
                continue
            details = json.loads(metrics)
            events[key] = {"type": category, "level": level, "evidence": details.get("native_type")}
            if numbered:
                events[key]["report_number"] = ordinal
            if details.get("decision_basis"):
                events[key]["decision_basis"] = details["decision_basis"]
        return list(reversed(events.values()))

    def previous_trip_warning(self, session, source):
        """Look up only the last completed trip containing this verified driver."""
        if not session.user_id or self.trip_id is None:
            return None
        with self._connection() as db, db:
            db.execute("BEGIN")
            previous, = db.execute("""
                SELECT MAX(s.trip_id) FROM memory_sessions AS origin
                JOIN memory_sessions AS s ON s.user_id=origin.user_id AND s.source=origin.source
                JOIN memory_trips AS t ON t.trip_id=s.trip_id
                WHERE origin.session_id=? AND origin.user_id=? AND origin.source=? AND origin.trip_id=?
                  AND s.trip_id<origin.trip_id AND t.completed=1 AND s.ended_at IS NOT NULL
            """, (session.session_id, session.user_id, source, self.trip_id)).fetchone()
            if previous is None:
                return None
            warning = db.execute("""
                SELECT e.event_type, e.metrics_json FROM memory_episodes AS e
                JOIN memory_sessions AS s ON s.session_id=e.session_id
                WHERE s.trip_id=? AND s.user_id=? AND s.source=? AND e.kind='warning'
                ORDER BY e.timestamp DESC, e.rowid DESC LIMIT 1
            """, (previous, session.user_id, source)).fetchone()
        if warning is None:
            return {"warning": None}
        return {"warning": {"type": warning[0], "evidence": json.loads(warning[1]).get("native_type")}}

    @contextmanager
    def _connection(self):
        path = self.path.as_uri() + "?mode=ro" if self.read_only else self.path
        with closing(sqlite3.connect(path, uri=self.read_only, timeout=5)) as db:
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
            db.execute("""
                INSERT INTO memory_sessions(session_id,user_id,started_at,ended_at,source,trip_id)
                VALUES (?,?,?,NULL,?,?)
            """, (session.session_id, user_id, timestamp, source, self.trip_id))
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
                WHERE origin.session_id=? AND origin.source=? AND s.trip_id IS origin.trip_id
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
                WHERE origin.session_id=? AND origin.source=? AND s.trip_id IS origin.trip_id
                  AND {scope} AND e.timestamp<=?
                ORDER BY e.timestamp DESC, e.event_id DESC, e.session_id DESC LIMIT ?
            """, (session.session_id, source, *params, as_of, limit)).fetchall()
        return [Episode(key, kind, HistoricalEvent(*attrs, json.loads(metrics)))
                for key, kind, *attrs, metrics in rows]
