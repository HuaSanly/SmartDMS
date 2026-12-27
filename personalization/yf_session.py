"""Driver memory and stable SQLite episodes for the yf Decision/VoiceManager pipeline."""
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from identity import DriverProfile, FaceEncoder, IdentityService, SQLiteIdentityRepository
from identity.__main__ import read_image
from identity.contracts import HistoricalEvent
from interaction.cloud_policy import audit, report_fields
from interaction.deepseek import DeepSeekAnswers, DeepSeekClient, local_api_key
from interaction.driver_questions import draft_answer, profile_answer
from interaction.reply_tone import format_reply, reply_tone
from .baseline import METRICS
from .context import build_context
from .engine import DriverMemory, Snapshot
from .repository import Episode, MemoryStore
from .state import from_modules

FATIGUE_TYPES = {"mild_fatigue", "moderate_fatigue", "severe_fatigue", "drowsy_nod", "eyes_closed"}


@dataclass
class RiskEpisode:
    key: str
    kind: str
    owner: str | None
    seen_levels: set = field(default_factory=set)
    native_type: str | None = None


@dataclass(frozen=True)
class QuestionScope:
    snapshot: Snapshot
    frames: tuple
    generation: int


class YfDriverSession:
    """Observe the existing pipeline. VoiceManager remains the only player."""

    def __init__(self, directory, recognize, *, source="perception", cloud=None, memory_db=None, gallery_key=None):
        self.directory = Path(directory)
        self.recognize = recognize
        self.cloud = cloud
        self._owner = self._grant = self._preview = self._report = None
        self._generation = 0
        self.cancel_dialogue = None
        self._risk = None
        self._closed = False
        self._incomplete = set()
        self.memory = DriverMemory(MemoryStore(memory_db or self.directory / "trip.sqlite3"), source=source)
        self.audit = self.directory / "risk_audit.sqlite3"
        with closing(sqlite3.connect(self.audit)) as db, db:
            db.executescript("""
                CREATE TABLE episodes(
                    event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, type TEXT NOT NULL,
                    opened_at REAL NOT NULL, peak_level INTEGER NOT NULL, ended_at REAL, end_reason TEXT
                );
                CREATE TABLE voice_receipts(
                    playback_id TEXT PRIMARY KEY, event_id TEXT NOT NULL REFERENCES episodes(event_id),
                    voice_id TEXT NOT NULL, status TEXT NOT NULL, reported_at REAL NOT NULL
                );
            """)
        self.memory.store.begin_trip(gallery_key)
        self.identity = None
        self.profile = None
        self.last_verified = self.candidate = None
        self.active = None
        self.updates = []
        self.identities = Counter()
        self.profiles = Counter()
        self.fatigue_levels = Counter()
        self.fatigue_modes = Counter()
        self.max_valid_eye_seconds = 0.0
        self.risk_quality = Counter()
        self.risk_levels = Counter()
        self.perception_frames = Counter()
        self.first_at = self.last_at = None

    @classmethod
    def open_video(cls, directory, models, photos, identity_db, *, use_cloud=False, memory_db=None):
        cloud = None
        if use_cloud:
            key = local_api_key()
            if key:
                cloud = DeepSeekAnswers(DeepSeekClient(key))
            else:
                audit("connection", "local_no_key")
        encoder = FaceEncoder(models)
        directory.mkdir(parents=True, exist_ok=False)
        repo = SQLiteIdentityRepository(identity_db or directory / "enrollment.sqlite3")
        identity = IdentityService(encoder, repo)
        if photos:
            identity.register(DriverProfile("D-01", voice_style="warm"), (read_image(p) for p in photos))
        if identity_db and memory_db is None:
            memory_db = Path(identity_db).with_name(Path(identity_db).name + ".memory.sqlite3")
        return cls(directory, identity.recognize, cloud=cloud, memory_db=memory_db,
                   gallery_key=str(repo.path) if identity_db else None)

    def identify(self, frame, now):
        if self._closed:
            raise RuntimeError("Trip already ended")
        try:
            result = self.recognize(frame)
        except Exception:
            self._change_owner(None)
            self.profile = self.identity = None
            raise
        self.identities[result.status] += 1
        self.identity = None
        self.profile = None
        if result.status != "matched" or result.profile is None:
            self.candidate = None
            self._change_owner(None)
            return ("no_driver" if result.status == "no_face" else "identifying"), None

        driver = result.profile.user_id
        if self.last_verified not in (None, driver) and (
            self.candidate is None or self.candidate[0] != driver or now - self.candidate[1] > .5
        ):
            self._change_owner(None)
            self.candidate = (driver, now)
            return "identifying", None
        self._change_owner(driver)
        self.last_verified = driver
        self.candidate = None
        profile = result.profile.as_pipeline_mapping()
        prior = self.memory.snapshot
        baseline = (prior.baseline if prior is not None and prior.session.user_id == driver
                    else self.memory.store.load_baseline(driver, self.memory.source))
        if baseline and baseline.updated_at <= now:
            profile.update(baseline.values, calibration_source=baseline.source,
                           calibration_version=str(baseline.revision))
        elif result.profile.calibration.source != self.memory.source:
            profile.update(dict.fromkeys(METRICS), calibration_source="unavailable", calibration_version=None)
        self.identity, self.profile = result, profile
        self.profiles[driver] += 1
        return "monitoring", profile

    def _change_owner(self, owner):
        if owner != self._owner:
            self.revoke_cloud()
            self._owner = owner
            self._risk = None

    def revoke_cloud(self):
        self._generation += 1
        if self._grant is not None or self._preview is not None:
            audit("consent", "revoked")
        self._grant = self._preview = None
        if self.cancel_dialogue is not None:
            self.cancel_dialogue()

    def authorize_questions(self, user_id):
        """Called after the driver explicitly accepts the question disclosure notice."""
        snapshot = self.memory.snapshot
        if (self._closed or not user_id or self._owner != user_id or not snapshot
                or snapshot.session.user_id != user_id or self.cloud is None):
            return False
        self._grant = snapshot.session.session_id
        audit("question", "granted")
        return True

    def _observe_risk(self, level):
        if level != self._risk:
            self._generation += 1
            if self.cancel_dialogue is not None and level != 0:
                self.cancel_dialogue()
        self._risk = level

    def _end(self, reason):
        if self.active is not None:
            self.updates.append(("end", self.active, reason))
            self.active = None

    def prepare_event(self, state, decision_result):
        """Assign episode IDs before native voice queuing. No SQLite I/O here."""
        self.updates.clear()
        self._observe_risk(state["risk_level"] if decision_result is not None else None)
        if decision_result and decision_result.get("session_changed"):
            self.revoke_cloud()
        owner = self.profile["user_id"] if self.profile else None
        if self.active is not None and (
            self.active.owner != owner or bool(decision_result and decision_result.get("session_changed"))
        ):
            self._end("identity_or_stream_changed")
        if decision_result is None:
            state.update(risk_level=None, active_events=[])
            return
        level = state["risk_level"]
        if level == 0:
            self._end("decision_recovered")
            return
        events = state["active_events"]
        if level not in (1, 2) or not events:
            return
        # yf returns at most one fresh winner, and retains its aggregate level during holds.
        event = events[0]
        native_type = event["type"]
        kind = "fatigue" if native_type in FATIGUE_TYPES else native_type
        if self.active is not None and self.active.kind != kind:
            self._end("primary_risk_changed")
        if self.active is None:
            self.active = RiskEpisode(uuid4().hex, kind, owner)
        self.active.native_type = native_type
        if level not in self.active.seen_levels:
            self.active.seen_levels.add(level)
            self.updates.append(("detect", self.active, (level, native_type)))
        state["active_events"] = [{**event, "archive_event_id": self.active.key}, *events[1:]]

    def record_frame(self, state, voice):
        now = state["timestamp"]
        risk = state["risk_level"]
        self._observe_risk(risk)
        eyes = state.get("eye_gaze")
        fatigue = state.get("fatigue") or {}
        quality = fatigue.get("quality") or {}
        mode = quality.get("detection_mode")
        if mode is not None:
            self.fatigue_modes[mode] += 1
        self.max_valid_eye_seconds = max(self.max_valid_eye_seconds, quality.get("valid_observation_sec", 0.0))
        self.risk_quality[(state.get("llm_summary") or {}).get("quality", "unavailable")] += 1
        if isinstance(eyes, dict) and quality.get("data_valid") is True:
            fatigue_level = fatigue.get("fatigue_level")
            if type(fatigue_level) is int and fatigue_level >= 0:
                eyes = {**eyes, "is_fatigued": fatigue_level > 0}
        observation = state.get("behavior_observation") or {}
        behavior = state.get("behaviors") if observation.get("state") == "observed" else None
        frame = from_modules(state["frame_id"], now, head=state.get("head"), eye=eyes, behaviors=behavior)
        snapshot = self.memory.ingest(frame, self.identity, risk_level=risk)
        if risk is None or (state.get("llm_summary") or {}).get("quality") != "full":
            self._incomplete.add(snapshot.session.session_id)
        self.risk_levels[str(risk) if risk is not None else "unknown"] += 1
        fatigue_level = fatigue.get("fatigue_level")
        if type(fatigue_level) is int:
            self.fatigue_levels[str(fatigue_level)] += 1
        for name in ("head", "eye_gaze", "fatigue"):
            if state.get(name) is not None:
                self.perception_frames[name] += 1
        if self.first_at is None:
            self.first_at = now
        self.last_at = now
        finalized_voice = voice and voice.get("source") == "local" and voice.get("status") in ("played", "failed")
        if not self.updates and not finalized_voice:
            return
        with closing(sqlite3.connect(self.audit)) as db, db:
            for action, episode, value in self.updates:
                if action == "end":
                    db.execute("UPDATE episodes SET ended_at=?,end_reason=? WHERE event_id=? AND ended_at IS NULL",
                               (now, value, episode.key))
                else:
                    level, native_type = value
                    db.execute("""
                        INSERT INTO episodes VALUES (?,?,?,?,?,NULL,NULL)
                        ON CONFLICT(event_id) DO UPDATE SET peak_level=max(peak_level,excluded.peak_level)
                    """, (episode.key, snapshot.session.session_id, episode.kind, now, level))
                    self._record(snapshot, episode.key, episode.kind, level, "detected",
                                 f"{episode.key}:level:{level}", metrics={"native_type": native_type})
            if finalized_voice and voice.get("event_id") and voice.get("playback_id"):
                episode = db.execute("SELECT session_id,type,peak_level FROM episodes WHERE event_id=?",
                                     (voice["event_id"],)).fetchone()
                if episode:
                    inserted = db.execute("INSERT OR IGNORE INTO voice_receipts VALUES (?,?,?,?,?)",
                                          (voice["playback_id"], voice["event_id"], voice["id"], voice["status"], now))
                    if inserted.rowcount and voice["status"] == "played" and episode[0] == snapshot.session.session_id:
                        native = self.active.native_type if self.active and self.active.key == voice["event_id"] else None
                        self._record(snapshot, voice["event_id"], episode[1], 2, "warning", voice["playback_id"],
                                     metrics={"native_type": native} if native else None)

    def _record(self, snapshot, key, name, level, kind, record_id, *, metrics=None):
        self.memory.record(Episode(key, kind, HistoricalEvent(
            record_id, snapshot.session.session_id, name, level, snapshot.frame.timestamp, metrics or {})))

    def capture_question(self, user_id):
        """Freeze the frame and its history boundary without querying SQLite on the audio thread."""
        generation = self._generation
        snapshot = self.memory.snapshot
        if snapshot is None or snapshot.session.user_id != user_id or user_id != self._owner:
            raise ValueError("Driver context unavailable")
        frames = tuple(self.memory.frames.copy())
        if not frames or frames[-1] is not snapshot.frame:
            raise ValueError("Driver frame changing")
        return QuestionScope(snapshot, frames, generation)

    def question_current(self, scope):
        current = self.memory.session
        return (not self._closed and scope.generation == self._generation and current is not None
                and current.session_id == scope.snapshot.session.session_id
                and self._owner == scope.snapshot.session.user_id)

    def answer(self, question, *, upstream=None, emotion=None, scope=None, cancelled=None):
        if scope is None:
            scope = self.capture_question(self._owner)

        def active():
            return self.question_current(scope) and not (cancelled and cancelled())

        discarded = {"text": "", "source": "discarded", "tone": "neutral"}
        if not active():
            return discarded
        snapshot = scope.snapshot
        if snapshot.session.user_id is None and self.cancel_dialogue is not None:
            return {"text": "当前尚未确认驾驶员身份。", "source": "local", "tone": "neutral"}
        context = build_context(self.memory, snapshot=snapshot, frames=scope.frames)
        if not isinstance(question, str) or not 0 < len(question.strip()) <= 200:
            raise ValueError("Enter a question between 1 and 200 characters")
        personal = profile_answer(question, snapshot.profile, context)
        if personal is not None:
            tone = reply_tone(question, emotion=emotion, risk_level=snapshot.risk_level)
            if not active():
                return discarded
            return {"text": format_reply(personal, tone, snapshot.source), "source": "local", "tone": tone}
        if self.cloud is not None:
            def permitted():
                return active() and self._grant == snapshot.session.session_id and self._risk == 0

            item = self.cloud.answer_result(question, context, upstream=upstream, emotion=emotion,
                                            permitted=permitted)
            source = item.source
        else:
            item = draft_answer(question, context, upstream=upstream, emotion=emotion)
            source = "local"
        if not active():
            return discarded
        return {"text": item.text, "source": source, "tone": item.tone}

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.revoke_cloud()
        if self.active is not None and self.last_at is not None:
            with closing(sqlite3.connect(self.audit)) as db, db:
                db.execute("UPDATE episodes SET ended_at=?,end_reason=? WHERE event_id=? AND ended_at IS NULL",
                           (self.last_at, "trip_ended", self.active.key))
            self.active = None
        self.memory.finish()
        self.memory.store.finish_trip()

    def report(self, answers=(), *, playback="VoiceManager", risk_source=None):
        with closing(sqlite3.connect(self.audit)) as db:
            db.row_factory = sqlite3.Row
            events = [dict(item) for item in db.execute("SELECT * FROM episodes ORDER BY opened_at,event_id")]
            receipts = [dict(item) for item in db.execute("SELECT * FROM voice_receipts ORDER BY reported_at")]
        with closing(sqlite3.connect(self.memory.store.path)) as db:
            persisted = db.execute("""
                SELECT COUNT(DISTINCT e.episode_key) FROM memory_episodes AS e
                JOIN memory_sessions AS s ON s.session_id=e.session_id
                WHERE s.trip_id=? AND e.kind='detected'
            """, (self.memory.store.trip_id,)).fetchone()[0]
        if persisted != len(events):
            raise RuntimeError("Risk archive and driver memory totals disagree")
        levels = dict(Counter(event["peak_level"] for event in events))
        if risk_source is None:
            risk_source = "模拟感知输入" if self.memory.source == "synthetic" else "本地录像感知"
        report = {
            "decision": "yf.RiskDecision", "risk_source": risk_source,
            "risk_evidence": self.memory.source, "audio_mode": playback,
            "duration_sec": 0 if self.first_at is None else self.last_at - self.first_at,
            "identity_statuses": dict(self.identities), "profile_frames": dict(self.profiles),
            "perception_frames": dict(self.perception_frames), "fatigue_levels": dict(self.fatigue_levels),
            "fatigue_modes": dict(self.fatigue_modes), "max_valid_eye_seconds": self.max_valid_eye_seconds,
            "risk_frames": dict(self.risk_levels), "risk_quality": dict(self.risk_quality),
            "unique_detected_events": len(events),
            "events_by_peak_level": levels, "observed_response_count": 0,
            "delivery": {"handoff_count": sum(item["status"] == "played" for item in receipts),
                         "failed_count": sum(item["status"] == "failed" for item in receipts)},
            "episodes": events, "voice_receipts": receipts, "answers": list(answers),
        }
        self._write_report(report)
        self._report = report
        self._preview = None
        return report

    def preview_report(self, user_id):
        """Only the last verified driver may preview their own closed segments."""
        self._preview = None
        if (not self._closed or not self._report or not self.cloud or not user_id
                or user_id != self._owner or self._risk != 0):
            return None
        with closing(sqlite3.connect(self.memory.store.path)) as db:
            rows = db.execute(
                "SELECT session_id, ended_at-started_at FROM memory_sessions "
                "WHERE user_id=? AND source=? AND ended_at IS NOT NULL AND trip_id=?",
                (user_id, self.memory.source, self.memory.store.trip_id),
            ).fetchall()
        if not rows:
            return None
        ids = {row[0] for row in rows}
        with closing(sqlite3.connect(self.audit)) as db:
            db.row_factory = sqlite3.Row
            events = [event for event in db.execute("SELECT event_id,session_id,type FROM episodes")
                      if event["session_id"] in ids]
            keys = {event["event_id"] for event in events}
            reminders = sum(row[0] in keys for row in db.execute(
                "SELECT event_id FROM voice_receipts WHERE status='played'"))
        self._preview = report_fields(sum(row[1] for row in rows), reminders, events,
                                      missing=bool(ids & self._incomplete))
        return self._preview

    def share_report(self, preview):
        """Confirm precisely the pending preview once, after the local report exists."""
        if preview is None or preview is not self._preview:
            audit("report", "blocked")
            return None
        self._preview = None
        generation = self._generation
        audit("report", "granted")

        def permitted():
            return self._closed and generation == self._generation

        summary = self.cloud.report(preview, permitted=permitted)
        if not permitted():
            return None
        if summary and self.memory.source == "synthetic":
            summary = "【合成演示】" + summary
        self._report["deepseek_summary"] = summary
        self._write_report(self._report)
        return summary

    def _write_report(self, report):
        lines = [
            "# SmartDMS · yf 真实 Decision 联调", "",
            f"- 风险来源 {report['risk_source']}，时长 {report['duration_sec']:.3f} 秒。",
            f"- 识别状态 {report['identity_statuses']}，已加载档案 {report['profile_frames']}。",
            f"- 返回感知结果的帧 {report['perception_frames']}，各风险等级帧数 {report['risk_frames']}。",
            f"- 疲劳判定数据模式 {report['fatigue_modes']}，眼部有效观测累计峰值 "
            f"{report['max_valid_eye_seconds']:.3f} 秒，Decision 数据质量 {report['risk_quality']}。",
            f"- SQLite 风险事件 {report['unique_detected_events']} 个，按最高等级 {report['events_by_peak_level']}。",
            f"- VoiceManager 播放完成 {report['delivery']['handoff_count']} 次，失败 {report['delivery']['failed_count']} 次。",
            f"- 音频方式 {report['audio_mode']}。未测量驾驶员响应。",
            "", "## 风险事件", "", "| ID | 类型 | 最高等级 | 起始秒 | 结束秒 | 原因 |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
        for event in report["episodes"]:
            lines.append(f"| {event['event_id']} | {event['type']} | {event['peak_level']} | "
                         f"{event['opened_at']:.3f} | {event['ended_at']:.3f} | {event['end_reason']} |")
        if report["answers"]:
            lines.extend(["", "## 驾驶员问答", ""])
            for item in report["answers"]:
                tone = item.get("tone", "neutral")
                label = item["source"] if tone == "neutral" else f"{item['source']} · {tone}"
                lines.append(f"- [{label}] {item['text']}")
        if "deepseek_summary" in report:
            lines.extend(["", "## DeepSeek 摘要", "", report["deepseek_summary"] or "云端摘要不可用，本地统计已保存。"])
        (self.directory / "trip_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.directory / "trip_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")
