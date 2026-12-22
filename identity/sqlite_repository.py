"""Small SQLite enrollment store. Phase 1/Demo databases use a different schema."""
from contextlib import closing, contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

import numpy as np

from .contracts import Calibration, DriverProfile
from .model import embedding_is_valid


class SQLiteIdentityRepository:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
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
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    def register(self, profile, template_id, templates, *, replace=False):
        if not profile.user_id.strip() or not template_id or not templates:
            raise ValueError("A driver ID, model ID and at least one template are required")
        if not all(embedding_is_valid(vec) for vec in templates):
            raise ValueError("All templates must contain 128 finite float32 values with nonzero norm")
        payload = json.dumps(asdict(profile), ensure_ascii=False, allow_nan=False)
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
        gallery = []
        for payload, data in rows:
            attrs = json.loads(payload)
            attrs["calibration"] = Calibration(**attrs["calibration"])
            gallery.append((DriverProfile(**attrs), np.frombuffer(data, dtype="<f4").astype(np.float32)))
        return gallery
