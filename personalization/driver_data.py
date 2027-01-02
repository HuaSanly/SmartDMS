"""Local profile management for the parked driver, including shared-trip redaction."""
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3

from identity.media import remove_media_file
from identity.settings import apply_settings
from .yf_session import write_report


def _redact(report, user_id):
    owners = {key: count for key, count in report["profile_frames"].items() if key != user_id}
    if not owners:
        return None
    events = [event for event in report["episodes"] if event["user_id"] != user_id]
    for index, event in enumerate(events, 1):
        event["report_number"] = index
    ids = {event["event_id"] for event in events}
    receipts = [row for row in report["voice_receipts"] if row["event_id"] in ids]
    result = {
        "redacted": True, "trip_id": report["trip_id"], "risk_evidence": report["risk_evidence"],
        "profile_frames": owners, "episodes": events, "voice_receipts": receipts,
        "unique_detected_events": len(events), "events_by_peak_level": dict(Counter(e["peak_level"] for e in events)),
        "delivery": {"handoff_count": sum(r["status"] == "played" for r in receipts),
                     "failed_count": sum(r["status"] == "failed" for r in receipts)},
        "answers": [],
    }
    for key, owner in (("answers", "answer_owner"), ("deepseek_summary", "summary_owner")):
        if report.get(owner) in owners and key in report:
            result[key], result[owner] = report[key], report[owner]
    return result


class DriverData:
    def __init__(self, repo, memory_path, report_root):
        self.repo = repo
        self.memory = Path(memory_path).resolve()
        self.root = Path(report_root).resolve()

    def _connect(self, stack):
        db = stack.enter_context(closing(sqlite3.connect(self.repo.path.as_uri() + "?mode=rw", uri=True)))
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA secure_delete=ON")
        if self.memory.is_file():
            db.execute("ATTACH DATABASE ? AS memory", (self.memory.as_uri() + "?mode=rw",))
            db.execute("PRAGMA memory.secure_delete=ON")
        db.execute("BEGIN IMMEDIATE")
        stack.enter_context(db)
        if self.memory.is_file():
            if db.execute("SELECT 1 FROM memory.memory_trips WHERE gallery_key IS NOT ? LIMIT 1",
                          (str(self.repo.path),)).fetchone():
                raise ValueError("驾驶记忆库与当前身份库不匹配。")
            if db.execute("SELECT 1 FROM memory.memory_trips WHERE completed=0 LIMIT 1").fetchone():
                raise ValueError("请先结束正在进行的行程。")
        return db

    def save(self, profile, name, style, assist, seat, temperature, calibration=None, *, learn=False,
             wake_words=..., photo=..., avatar=...):
        if len(name.strip()) > 24 or (temperature is not None and not 16 <= temperature <= 30):
            raise ValueError("请检查昵称和空调温度。")
        updated = apply_settings(profile, {"voice_style": style, "seat_position_pct": seat,
                                           "cabin_temperature_c": temperature})
        extras = {**profile.extra_params, "post_alert_assist": assist, "learn_baseline": learn}
        for key, value in (("wake_words", wake_words), ("photo", photo), ("avatar", avatar)):
            if value is ...:
                continue
            if value is None or value == []:
                extras.pop(key, None)
            else:
                extras[key] = list(value) if key == "wake_words" else str(value)
        updated = replace(updated, name=name.strip() or None, extra_params=extras)
        return self._save_profile(profile, updated, calibration)

    def recalibrate(self, profile, calibration, *, photo=...):
        if (calibration.source != "perception" or calibration.ear_base is None
                or calibration.pitch_base is None or calibration.yaw_base is None):
            raise ValueError("请先完成驾驶姿态校准。")
        updated = profile
        if photo is not ...:
            extras = dict(profile.extra_params)
            if photo:
                extras["photo"] = str(photo)
            else:
                extras.pop("photo", None)
            updated = replace(profile, extra_params=extras)
        return self._save_profile(profile, updated, calibration)

    def _save_profile(self, profile, updated, calibration):
        with ExitStack() as stack:
            db = self._connect(stack)
            payload = self.repo._profile_payload(db, profile.user_id)
            if not payload or self.repo._decode_profile(payload) != profile:
                raise ValueError("档案已变化，请重新确认身份。")
            if calibration is not None:
                updated = replace(updated, calibration=calibration)
                if self.memory.is_file():
                    db.execute("DELETE FROM memory.memory_baselines WHERE user_id=? AND source='perception'",
                               (profile.user_id,))
            db.execute("UPDATE identity_profiles SET profile_json=? WHERE user_id=?",
                       (self.repo._encode_profile(updated), profile.user_id))
        return updated

    def _reports(self, db, user_id):
        columns = {col[1] for col in db.execute("PRAGMA memory.table_info(memory_trips)")}
        location = "t.report_dir" if "report_dir" in columns else "NULL"
        trips = db.execute(f"""
            SELECT DISTINCT t.trip_id, {location} FROM memory.memory_trips t
            JOIN memory.memory_sessions s ON t.trip_id=s.trip_id WHERE s.user_id=?
        """, (user_id,)).fetchall()
        for trip_id, directory in trips:
            paths = [Path(directory) / "trip_report.json"] if directory else self.root.glob("*/trip_report.json")
            ids = {row[0] for row in db.execute("""
                SELECT DISTINCT e.episode_key FROM memory.memory_episodes e
                JOIN memory.memory_sessions s ON s.session_id=e.session_id
                WHERE s.trip_id=? AND e.kind='detected'
            """, (trip_id,))}
            matches = []
            for path in paths:
                if not path.is_file() or path.is_symlink():
                    continue
                report = json.loads(path.read_text(encoding="utf-8"))
                if (report.get("trip_id") == trip_id and user_id in report["profile_frames"]
                        and {event["event_id"] for event in report["episodes"]} == ids):
                    matches.append((path.parent, report))
            if len(matches) != 1:
                raise ValueError("无法唯一定位关联报告，请检查报告目录后重试。")
            yield matches[0]

    def delete(self, user_id):
        """Remove the selected profile and its history. Restore report files on a failed write."""
        originals = {}
        media_paths = []
        try:
            with ExitStack() as stack:
                db = self._connect(stack)
                payload = self.repo._profile_payload(db, user_id)
                if payload is None:
                    raise ValueError("档案已不存在。")
                profile = self.repo._decode_profile(payload)
                extra = profile.extra_params or {}
                base = self.repo.path.parent
                media_paths.append(base / "photos" / (Path(extra["photo"]).name if extra.get("photo") else f"{user_id}.jpg"))
                media_paths.append(base / "avatars" / (Path(extra["avatar"]).name if extra.get("avatar") else f"{user_id}.png"))
                if self.memory.is_file():
                    for directory, report in self._reports(db, user_id):
                        remaining = _redact(report, user_id)
                        audit = directory / "risk_audit.sqlite3"
                        if audit.is_file():
                            conn = stack.enter_context(closing(sqlite3.connect(audit.as_uri() + "?mode=rw", uri=True)))
                            stack.enter_context(conn)
                            conn.execute("PRAGMA secure_delete=ON")
                            conn.execute("BEGIN IMMEDIATE")
                            for event in report["episodes"]:
                                if event["user_id"] == user_id:
                                    conn.execute("DELETE FROM voice_receipts WHERE event_id=?", (event["event_id"],))
                                    conn.execute("DELETE FROM episodes WHERE event_id=?", (event["event_id"],))
                        files = [directory / "trip_report.json", directory / "trip_report.md"]
                        if not remaining or not remaining["answers"]:
                            files.extend(directory.glob("answer_*.wav"))
                        files.extend(directory.glob("voice-timing-*.jsonl"))
                        for path in files:
                            if path.is_symlink():
                                raise ValueError("报告路径无效。")
                            if path.exists():
                                originals[path] = path.read_bytes()
                                path.unlink()
                        if remaining:
                            write_report(directory, remaining)
                    trips = [row[0] for row in db.execute(
                        "SELECT DISTINCT trip_id FROM memory.memory_sessions WHERE user_id=?", (user_id,))]
                    db.execute("""DELETE FROM memory.memory_episodes WHERE session_id IN
                                  (SELECT session_id FROM memory.memory_sessions WHERE user_id=?)""", (user_id,))
                    db.execute("DELETE FROM memory.memory_sessions WHERE user_id=?", (user_id,))
                    db.execute("DELETE FROM memory.memory_baselines WHERE user_id=?", (user_id,))
                    db.executemany("""DELETE FROM memory.memory_trips WHERE trip_id=? AND NOT EXISTS
                                      (SELECT 1 FROM memory.memory_sessions WHERE trip_id=memory_trips.trip_id)""",
                                   [(trip,) for trip in trips])
                db.execute("DELETE FROM identity_profiles WHERE user_id=?", (user_id,))
        except Exception:
            for path, content in originals.items():
                path.write_bytes(content)
            raise
        for media in media_paths:
            remove_media_file(media)
