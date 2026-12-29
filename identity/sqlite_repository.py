"""Small SQLite enrollment store. Phase 1/Demo databases use a different schema."""
from contextlib import closing, contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

import numpy as np

from .contracts import Calibration, DriverProfile
from .model import embedding_is_valid
from .settings import apply_settings

_VEHICLE_SETTINGS = ("seat_position_pct", "cabin_temperature_c")


class SQLiteIdentityRepository:
    def __init__(self, path: str | Path, *, read_only=False):
        self.path = Path(path).resolve()
        self.read_only = read_only
        if read_only:
            return
        with self._connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            tables = {name for (name,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )}
            if tables and tables != {"identity_profiles", "identity_templates"}:
                raise ValueError("Use a separate Phase 2 database; existing schema is not supported")
            db.execute("""
                CREATE TABLE IF NOT EXISTS identity_profiles (
                    user_id TEXT PRIMARY KEY, profile_json TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS identity_templates (
                    user_id TEXT NOT NULL REFERENCES identity_profiles ON DELETE CASCADE,
                    model_id TEXT NOT NULL, sample_no INTEGER NOT NULL,
                    embedding BLOB NOT NULL CHECK(length(embedding) = 512),
                    PRIMARY KEY (user_id, model_id, sample_no)
                )
            """)

    @contextmanager
    def _connection(self):
        path = self.path.as_uri() + "?mode=ro" if self.read_only else self.path
        with closing(sqlite3.connect(path, uri=self.read_only, timeout=5)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    @staticmethod
    def _encode_profile(profile):
        """Keep the team's DriverProfile JSON shape and store extensions in extra_params."""
        attrs = asdict(profile)
        for field in _VEHICLE_SETTINGS:
            value = attrs.pop(field)
            if value is not None:
                attrs["extra_params"][field] = value
        return json.dumps(attrs, ensure_ascii=False, allow_nan=False)

    @staticmethod
    def _decode_profile(payload):
        attrs = json.loads(payload)
        extras = attrs.get("extra_params", {})
        for field in _VEHICLE_SETTINGS:
            if field in extras:
                attrs.setdefault(field, extras.pop(field))
        attrs["calibration"] = Calibration(**attrs["calibration"])
        return DriverProfile(**attrs)

    @staticmethod
    def _profile_payload(db, user_id):
        row = db.execute("SELECT profile_json FROM identity_profiles WHERE user_id=?", (user_id,)).fetchone()
        return row[0] if row else None

    def get_profile(self, user_id: str) -> DriverProfile | None:
        """Read the saved profile directly without loading face templates."""
        with self._connection() as db:
            payload = self._profile_payload(db, user_id)
        return self._decode_profile(payload) if payload is not None else None

    def update_settings(self, user_id: str, changes, *, calibration_source=None) -> DriverProfile:
        """Merge a settings patch atomically, leaving biometric templates untouched."""
        with self._connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            payload = self._profile_payload(db, user_id)
            if payload is None:
                raise KeyError(user_id)
            profile = apply_settings(self._decode_profile(payload), changes, calibration_source=calibration_source)
            db.execute("UPDATE identity_profiles SET profile_json=? WHERE user_id=?",
                       (self._encode_profile(profile), user_id))
        return profile

    def register(self, profile, template_id, templates, *, replace=False):
        if not profile.user_id.strip() or not template_id or not templates:
            raise ValueError("A driver ID, model ID and at least one template are required")
        if not all(embedding_is_valid(vec) for vec in templates):
            raise ValueError("All templates must contain 128 finite float32 values with nonzero norm")
        payload = self._encode_profile(profile)
        with self._connection() as db, db:
            if replace:
                db.execute("""
                    INSERT INTO identity_profiles VALUES (?,?)
                    ON CONFLICT(user_id) DO UPDATE SET profile_json=excluded.profile_json
                """, (profile.user_id, payload))
                db.execute("DELETE FROM identity_templates WHERE user_id=? AND model_id=?",
                           (profile.user_id, template_id))
            else:
                db.execute("INSERT INTO identity_profiles VALUES (?,?)", (profile.user_id, payload))
            db.executemany("INSERT INTO identity_templates VALUES (?,?,?,?)",
                           [(profile.user_id, template_id, i, vec.astype("<f4").tobytes())
                            for i, vec in enumerate(templates)])

    def gallery(self, template_id):
        with self._connection() as db:
            rows = db.execute("""
                SELECT p.profile_json, t.embedding
                FROM identity_templates AS t JOIN identity_profiles AS p USING(user_id)
                WHERE t.model_id=? ORDER BY t.user_id, t.sample_no
            """, (template_id,)).fetchall()
        return [(self._decode_profile(payload), np.frombuffer(data, dtype="<f4").astype(np.float32))
                for payload, data in rows]
