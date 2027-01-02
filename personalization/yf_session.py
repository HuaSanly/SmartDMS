"""Driver memory and stable SQLite episodes for the yf Decision/VoiceManager pipeline."""
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
import sqlite3
from tempfile import mkdtemp
from threading import Lock
from time import monotonic, time
from uuid import uuid4

from identity import DriverProfile, FaceEncoder, IdentityService, SQLiteIdentityRepository
from identity.__main__ import read_image
from identity.service import GUEST_STATUSES, IdentityResult
from identity.temporal import IdentityGate
from identity.paths import DriverPaths, memory_path
from identity.contracts import HistoricalEvent
from interaction.cloud_policy import audit, report_fields, review_context
from interaction.deepseek import DeepSeekAnswers, DeepSeekClient, local_api_key
from interaction.driver_questions import (draft_answer, driving_advice, explain_basis, explain_review, profile_answer,
                                          normalize_voice_question, question_intent, review_index)
from interaction.reply_tone import DialoguePreferences, EMPATHY, emotion_only, format_reply, reply_tone, turn_emotion
from interaction.vehicle import make_command, read_vehicle
from utils import get_logger, is_module_enabled
from .baseline import METRICS
from .context import build_context
from .engine import DriverMemory, Snapshot
from .repository import Episode, MemoryStore
from .state import from_modules

FATIGUE_TYPES = {"mild_fatigue", "moderate_fatigue", "severe_fatigue", "drowsy_nod", "eyes_closed"}
logger = get_logger(__name__)
INTENT_QUESTIONS = {
    "current_blinks": "我每分钟眨几次眼", "baseline_blinks": "我的眨眼率基线是多少",
    "baseline": "我的个人基线是多少", "status": "我现在状态怎么样", "reminder": "刚才为什么提醒我",
    "previous_reminder": "我上次开车为什么被提醒", "history": "查看驾驶历史", "upstream": "当前有什么提示",
    "temperature": "我的空调温度是多少", "seat": "我的座椅位置是多少", "preference": "我的语音偏好是什么",
    "advice": "如何缓解疲劳", "control": "把空调调到指定温度",
}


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


class ReportReview:
    """Shared review of a closed report and the current driver's recorded events."""

    def capture_report_question(self, user_id):
        scope = self._report_scope
        if not scope or not self.question_current(scope) or user_id != self._owner:
            raise ValueError("No verified driver report available")
        return scope

    def report_for_chat(self, scope):
        if not self.question_current(scope) or not self._owner:
            raise ValueError("驾驶员报告已失效")
        events = self.memory.store.review_events(self._owner, self.memory.source, numbered=True)
        if events is None:
            raise ValueError("无法读取本人行程记录")
        report = self._report
        missing = None
        quality = report.get("risk_quality")
        if (quality and set(report["profile_frames"]) == {self._owner}
                and sum(quality.values()) == report["profile_frames"][self._owner]):
            missing = {"部分或缺失观测帧": sum(count for name, count in quality.items() if name != "full")}
        context = review_context(events, missing=missing)
        if self.memory.source == "synthetic":
            context["报告来源"] = "模拟演示"
        return context

    def report_dialogue_style(self, question, emotion, *, scope, cancelled):
        """Apply explicit commands locally before forwarding ordinary report questions."""
        def active():
            return self.question_current(scope) and not cancelled()

        if not active():
            return {"source": "discarded"}
        emotion = turn_emotion(question, emotion)
        personal = self._personalized(question, emotion, closed=True, active=active, respond_to_emotion=False)
        if personal is not None:
            return personal
        tone = reply_tone(question, emotion=emotion, risk_level=0)
        result = self._style({"source": "deepseek", "tone": tone}, question, emotion, closed=True)
        result["brief"] = self._preferences.brief
        # The driver's preferred voice can be calm even when there is no emotional cue.
        result["comfort"] = emotion in ("sad", "frustrated")
        return result

    def _personalized(self, question, emotion, *, closed, active, respond_to_emotion=True):
        """Resolve local preferences before any cloud routing, using the current driver's scope."""
        if not self.profile or self.profile["user_id"] != self._owner or not active():
            return None
        preferences = self._preferences
        risk = 0 if closed else self._risk
        if risk in (1, 2):
            return None
        message = preferences.respond(normalize_voice_question(question), self.profile.get("voice_style"))
        if message is not None:
            return {"text": message, "source": "local", "tone": preferences.effective_style(
                self.profile.get("voice_style")), "rate": preferences.rate, "preserve_history": True}
        if respond_to_emotion and emotion_only(question):
            tone = reply_tone(question, emotion=emotion, risk_level=risk)
            message = EMPATHY.get(tone)
            if message:
                return {"text": message, "source": "local", "tone": tone, "rate": preferences.rate}
        return None

    def _style(self, result, question, emotion, *, closed=False):
        if result["source"] == "discarded" or not self.profile or (not closed and self._risk != 0):
            return result
        preferences = self._preferences
        tone = result["tone"]
        if tone == "neutral" and emotion is None:
            tone = reply_tone(question, emotion=None, risk_level=0)
            if tone == "neutral":
                tone = preferences.effective_style(self.profile.get("voice_style"))
        result.update(tone=tone, rate=preferences.rate)
        if result.get("continue_listening") is False:
            result["brief"] = preferences.brief
        return result

    def _review_answer(self, question, emotion, *, closed=False):
        generation = self._generation
        owner = self._owner
        previous = any(word in question for word in ("上次", "上一程", "上一趟", "上一次"))
        store = self.memory.store
        events = store.review_events(owner, self.memory.source, previous=previous, numbered=True)
        if not closed and not previous and events == []:
            prior = store.review_events(owner, self.memory.source, previous=True, numbered=True)
            if prior is not None:
                events, previous = prior, True
        selected = review_index(question, events or [])
        focus = self._review_focus
        if (selected is None and focus and focus[:3] == (generation, owner, previous)
                and any(word in question for word in ("级", "依据", "门槛", "多久", "为什么这么判"))):
            selected = focus[3]
        if generation == self._generation and owner == self._owner:
            self._review_focus = ((generation, owner, previous, selected)
                                  if any(e["report_number"] == selected for e in events or []) else None)
        text = explain_review(question, events, previous=previous, selected=selected,
                              brief=self._preferences.brief and (closed or self._risk == 0))
        tone = reply_tone(question, emotion=emotion, risk_level=0 if closed else self._risk)
        return {"text": format_reply(text, tone, self.memory.source), "source": "local", "tone": tone}

    def _closed_answer(self, question, intent, emotion, scope, cancelled):
        def active():
            return (scope is None or self.question_current(scope)) and not (cancelled and cancelled())

        if not active():
            return {"text": "", "source": "discarded", "tone": "neutral"}
        if not self._owner or not self.profile or self.profile["user_id"] != self._owner:
            return {"text": "当前尚未确认驾驶员身份。", "source": "local", "tone": "neutral"}
        emotion = turn_emotion(question, emotion)
        personal = self._personalized(question, emotion, closed=True, active=active)
        if personal is not None:
            return personal
        if intent == "advice":
            result = {"text": driving_advice(question), "source": "local", "tone": "neutral"}
            return self._style(result, question, emotion, closed=True)
        if intent == "control":
            return {"text": "报告复盘期间不能调节车内设备。", "source": "local", "tone": "neutral"}
        if intent != "review":
            result = {"text": "本次是本地复盘，您可以问我为什么触发了第一条提醒。", "source": "local", "tone": "neutral",
                      "continue_listening": False}
        else:
            result = self._review_answer(question, emotion, closed=True)
        return self._style(result, question, emotion, closed=True)


@dataclass(frozen=True)
class SavedReportScope:
    profile: DriverProfile
    risk_level: int = 0


class SavedReport(ReportReview):
    def __init__(self, path, identity_db, user_id, memory_db=None):
        self.directory = Path(path).resolve().parent
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(report, dict) or user_id not in report.get("profile_frames", {}):
            raise ValueError("报告中没有该驾驶员的档案")
        repo = SQLiteIdentityRepository(identity_db, read_only=True)
        profile = repo.get_profile(user_id)
        if not profile or profile.user_id != user_id:
            raise ValueError("驾驶员尚未注册")
        store = MemoryStore(memory_path(repo.path, memory_db), read_only=True)
        if not store.path.is_file():
            raise ValueError("找不到驾驶记忆库")
        source = report.get("risk_evidence")
        store.select_completed_trip(report.get("trip_id"), user_id, source, str(repo.path))
        events = store.review_events(user_id, source, numbered=True)
        recorded = [e for e in report["episodes"] if e.get("user_id") == user_id]
        if len(events) != len(recorded) or any(
            (e["report_number"], e["level"], e["type"], e.get("decision_basis")) !=
            (r["report_number"], r["peak_level"], r["type"], r.get("decision_basis"))
            for e, r in zip(reversed(events), recorded)
        ):
            raise ValueError("报告与驾驶记忆库中的事件不一致")
        self.memory = DriverMemory(store, source=source)
        self._report = report
        self.profile = profile.as_pipeline_mapping()
        self._owner = user_id
        self._generation = 0
        self._risk = 0
        self._review_focus = None
        self._preferences = DialoguePreferences()
        self._report_scope = SavedReportScope(profile)

    def question_current(self, scope):
        return scope is self._report_scope

    def answer(self, question, *, scope=None, cancelled=None, emotion=None):
        if not 0 < len(question.strip()) <= 200:
            raise ValueError("问题长度应为 1 到 200 个字符")
        intent = question_intent(question)
        if intent == "reminder" or "为什么是" in question:
            intent = "review"
        return self._closed_answer(question, intent, emotion, scope, cancelled)


class YfDriverSession(ReportReview):
    """Observe the existing pipeline. VoiceManager remains the only player."""

    def __init__(self, directory, recognize, *, source="perception", cloud=None, memory_db=None, gallery_key=None,
                 vehicle=None):
        self.directory = Path(directory)
        self.recognize = recognize
        self.cloud = cloud
        self.vehicle = vehicle
        self.allow_vehicle_commands = True
        self._vehicle_lock = Lock()
        self._pending_command = None
        self._owner = self._grant = self._preview = self._report = None
        self._speech_grant = None
        self._intent_grant = None
        self._review_focus = None
        self._preferences = DialoguePreferences()
        self._report_scope = None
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
        self.memory.store.begin_trip(gallery_key, report_dir=str(self.directory.resolve()))
        self.identity = None
        self.profile = None
        self.identity_gate = IdentityGate()
        self.active = None
        self.updates = []
        self.identities = Counter()
        self.profiles = Counter()
        self.risk_source = None
        self.started_at = time()
        self.ended_at = None
        self.driver_names = {}
        self.valid_levels = Counter()
        self.metric_sums = Counter()
        self.metric_counts = Counter()
        self.metric_peaks = {}
        self.gaze_zones = Counter()
        self.valid_eye_seconds = 0.0
        self.previous_eye_at = None
        self.fatigue_levels = Counter()
        self.fatigue_modes = Counter()
        self.max_valid_eye_seconds = 0.0
        self.risk_quality = Counter()
        self.risk_levels = Counter()
        self.perception_frames = Counter()
        self.first_at = self.last_at = None

    @classmethod
    def from_config(cls, params, *, use_cloud=False):
        """Standard runtime. Explicit enrollment is kept separate from monitoring."""
        if not is_module_enabled("storage", params):
            return None
        paths = DriverPaths.from_config(params)
        output = paths.reports
        output.mkdir(parents=True, exist_ok=True)
        directory = Path(mkdtemp(prefix="trip-", dir=output))
        if is_module_enabled("identity", params) and paths.database.is_file():
            try:
                return cls.open_video(directory, paths.models, None, paths.database, use_cloud=use_cloud,
                                      memory_db=paths.memory, existing_directory=True)
            except (OSError, ValueError, sqlite3.Error) as error:
                logger.warning("身份库或模型不可用，使用匿名行程：%s", error)
        else:
            logger.info("未配置可用的身份库，使用匿名行程")
        return cls(directory, lambda _: IdentityResult("anonymous", None, (), 0, 0), memory_db=paths.memory)

    @classmethod
    def open_video(cls, directory, models, photos, identity_db, *, use_cloud=False, memory_db=None,
                   existing_directory=False):
        cloud = None
        if use_cloud:
            key = local_api_key()
            if key:
                cloud = DeepSeekAnswers(DeepSeekClient(key))
            else:
                audit("connection", "local_no_key")
        encoder = FaceEncoder(models)
        if not existing_directory:
            directory.mkdir(parents=True, exist_ok=False)
        repo = SQLiteIdentityRepository(identity_db or directory / "enrollment.sqlite3")
        identity = IdentityService(encoder, repo)
        if photos:
            identity.register(DriverProfile("D-01", voice_style="warm"), (read_image(p) for p in photos))
        if identity_db:
            memory_db = memory_path(identity_db, memory_db)
        return cls(directory, identity.recognize, cloud=cloud, memory_db=memory_db,
                   gallery_key=str(repo.path) if identity_db else None)

    def identify(self, frame, now):
        if self._closed:
            raise RuntimeError("Trip already ended")
        try:
            result = self.recognize(frame)
        except Exception:
            self.identity_gate.update(None, now)
            self._change_owner(None)
            self.profile = self.identity = None
            raise
        return self.accept_identity(result, now)

    def clear_driver(self):
        self.revoke_cloud()
        self._owner = self._risk = None
        self.identity = self.profile = None
        self.identity_gate.reset()

    def accept_identity(self, result, now, *, live=False):
        self.identities[result.status] += 1
        self.identity = None
        self.profile = None
        verified, _ = self.identity_gate.update(result, now)
        if verified is None:
            self._change_owner(None)
            phase = {"no_face": "no_driver", "anonymous": "monitoring"}.get(result.status, "identifying")
            if live and result.status in GUEST_STATUSES:
                phase = "monitoring"
            return phase, None

        self.identity = verified
        return self.tracked_profile(now)

    def tracked_profile(self, now):
        """Refresh learned calibration and temporary preferences without another face probe."""
        verified = self.identity
        if verified is None:
            return "monitoring", None
        driver = verified.profile.user_id
        self._change_owner(driver)
        profile = verified.profile.as_pipeline_mapping()
        if self._preferences.style is not None:
            profile["dialogue_style"] = self._preferences.style
        prior = self.memory.snapshot
        baseline = (prior.baseline if prior is not None and prior.session.user_id == driver
                    else self.memory.store.load_baseline(driver, self.memory.source))
        if baseline and baseline.updated_at <= now:
            profile.update(baseline.values, calibration_source=baseline.source,
                           calibration_version=str(baseline.revision))
        elif verified.profile.calibration.source != self.memory.source:
            profile.update(dict.fromkeys(METRICS), calibration_source="unavailable", calibration_version=None)
        self.profile = profile
        self.profiles[driver] += 1
        if profile.get("name"):
            self.driver_names[driver] = profile["name"]
        return "monitoring", profile

    def _change_owner(self, owner):
        if owner != self._owner:
            self.revoke_cloud()
            self._owner = owner
            self._risk = None

    def revoke_cloud(self):
        self._generation += 1
        self._preferences = DialoguePreferences()
        self._pending_command = None
        self._speech_grant = None
        self._intent_grant = None
        self._review_focus = None
        if self._grant is not None or self._preview is not None:
            audit("consent", "revoked")
        self._grant = self._preview = None
        if self.cancel_dialogue is not None:
            self.cancel_dialogue()

    def authorize_intent(self, user_id):
        """The full question requires consent independent of event summaries and audio."""
        snapshot = self.memory.snapshot
        if (self._closed or self.cloud is None or not user_id or user_id != self._owner or
                not snapshot or snapshot.session.user_id != user_id or self._risk != 0 or not self._parking_confirmed()):
            return False
        self._intent_grant = snapshot.session.session_id
        return True

    def _parking_confirmed(self):
        # A connected vehicle must confirm the driver's parking declaration.
        return self.vehicle is None or read_vehicle(self.vehicle).parked is True

    def authorize_transcription(self, user_id, client):
        """Separate audio consent, bound to a verified driver and the current session."""
        snapshot = self.memory.snapshot
        if (self._closed or not user_id or user_id != self._owner or not snapshot
                or snapshot.session.user_id != user_id or self._risk != 0 or not self._parking_confirmed()):
            return False
        self._speech_grant = (snapshot.session.session_id, client)
        return True

    def transcription_for(self, user_id, cancelled):
        grant = self._speech_grant
        if grant is None or user_id != self._owner or self._risk != 0:
            return None
        scope = self.capture_question(user_id)
        if grant[0] != scope.snapshot.session.session_id:
            return None

        def permitted():
            return (not cancelled.is_set() and self._speech_grant is grant
                    and self.question_current(scope) and self._risk == 0)

        def transcribe(blocks, rate):
            if permitted():
                return grant[1].transcribe(blocks, rate, permitted=permitted)

        return transcribe

    def authorize_questions(self, user_id):
        """Called after the driver explicitly accepts the question disclosure notice."""
        snapshot = self.memory.snapshot
        if (self._closed or not user_id or self._owner != user_id or not snapshot
                or snapshot.session.user_id != user_id or self.cloud is None or not self._parking_confirmed()):
            return False
        self._grant = snapshot.session.session_id
        audit("question", "granted")
        return True

    def _observe_risk(self, level):
        if level != self._risk:
            self._generation += 1
            self._pending_command = None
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
            self.updates.append(("detect", self.active, (level, native_type, event.get("decision_basis"))))
        state["active_events"] = [{**event, "archive_event_id": self.active.key}, *events[1:]]

    def _observe_metrics(self, fatigue, eyes, now):
        # 在基线学习把 road_ahead 映射为 road 前统计原始分区。
        target = (eyes or {}).get("gaze_target")
        if eyes and eyes.get("gaze_valid") is True and isinstance(target, str) and target not in ("", "unknown"):
            self.gaze_zones[target] += 1
        metrics = fatigue.get("metrics") or {}
        quality = fatigue.get("quality") or {}
        if quality.get("data_valid") and metrics.get("current_eye_closure_sec") is not None:
            if self.previous_eye_at is not None:
                self.valid_eye_seconds += max(0, min(now - self.previous_eye_at, quality.get("valid_observation_sec", 0)))
            self.previous_eye_at = now
        else:
            self.previous_eye_at = None
        level = fatigue.get("fatigue_level")
        if quality.get("data_valid") is not True or level not in (0, 1, 2, 3):
            return
        self.valid_levels[str(level)] += 1
        for key, value in (("score", fatigue.get("fatigue_score")),
                           ("perclos", metrics.get("perclos_60s")),
                           ("blink_rate", metrics.get("blink_rate")),
                           ("eye_closure_sec", metrics.get("max_eye_closure_sec_10s"))):
            if type(value) in (float, int) and isfinite(value) and value >= 0:
                self.metric_sums[key] += value
                self.metric_counts[key] += 1
                self.metric_peaks[key] = max(self.metric_peaks.get(key, 0), value)

    def _fatigue_stats(self):
        stats = {"valid_frames": sum(self.valid_levels.values()), "level_frames": dict(self.valid_levels)}
        for key in ("score", "perclos", "blink_rate"):
            count = self.metric_counts[key]
            stats["avg_" + key] = round(self.metric_sums[key] / count, 6) if count else None
        for key in ("score", "perclos", "eye_closure_sec"):
            stats["max_" + key] = self.metric_peaks.get(key)
        stats["valid_eye_seconds"] = round(self.valid_eye_seconds, 6)
        return stats

    def record_frame(self, state, voice):
        now = state["timestamp"]
        risk = state["risk_level"]
        self._observe_risk(risk)
        eyes = state.get("eye_gaze")
        fatigue = state.get("fatigue") or {}
        self._observe_metrics(fatigue, eyes, now)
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
        profile = self.identity.profile if self.identity else None
        learn = bool(profile and profile.extra_params.get("learn_baseline") is True
                     and self.memory.source == "perception" and risk == 0 and mode == "full"
                     and (state.get("llm_summary") or {}).get("quality") == "full"
                     and quality.get("valid_observation_sec", 0) >= 30 and not behavior and behavior is not None
                     and eyes and eyes.get("gaze_valid") is True and eyes.get("gaze_target") == "road_ahead"
                     and eyes.get("gaze_confidence", 0) >= self.memory.learner.policy.min_confidence
                     and eyes.get("eyes_closed") is False and not eyes.get("eye_occluded")
                     and not (state.get("head") or {}).get("other_face_bboxes")
                     and eyes.get("is_fatigued") is False)
        if learn:
            eyes = {**eyes, "gaze_target": "road", "is_distracted": False}
        frame = from_modules(state["frame_id"], now, head=state.get("head"), eye=eyes, behaviors=behavior)
        snapshot = self.memory.ingest(frame, self.identity, risk_level=risk, calibration_approved=learn,
                                      geometry=learn)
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
                    level, native_type, basis = value
                    db.execute("""
                        INSERT INTO episodes VALUES (?,?,?,?,?,NULL,NULL)
                        ON CONFLICT(event_id) DO UPDATE SET peak_level=max(peak_level,excluded.peak_level)
                    """, (episode.key, snapshot.session.session_id, episode.kind, now, level))
                    metrics = {"native_type": native_type}
                    if basis:
                        metrics["decision_basis"] = basis
                    self._record(snapshot, episode.key, episode.kind, level, "detected",
                                 f"{episode.key}:level:{level}", metrics=metrics)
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
        if self._closed:
            return (scope is self._report_scope and self._report is not None
                    and scope.generation == self._generation and self._owner == scope.snapshot.session.user_id)
        current = self.memory.session
        return (not self._closed and scope.generation == self._generation and current is not None
                and current.session_id == scope.snapshot.session.session_id
                and self._owner == scope.snapshot.session.user_id)

    def _vehicle_answer(self, question, scope, active):
        text = "".join(question.split()).strip("。！？,.!?")
        with self._vehicle_lock:
            pending, self._pending_command = self._pending_command, None
            if text == "取消调节":
                return "已取消调节。"
            if self.vehicle is None or not self.allow_vehicle_commands:
                return "目前无法调节车内设备。"
            if not active() or not scope.snapshot.profile or self._risk != 0:
                return "请在身份确认、风险解除后再调节。"
            if not self._parking_confirmed() or not active():
                return "请先安全停车，等待车机确认停车状态。"
            if text == "确认调节":
                if not pending or pending[0] != scope.generation or pending[1] <= monotonic():
                    return "没有待确认的调节请求，请重新提出。"
                try:
                    applied = self.vehicle.apply_parked(pending[2]) is True
                except Exception:
                    logger.warning("车机未确认调节结果")
                    applied = False
                return "车机已确认调节完成。" if applied else "车机未确认调节完成，请检查设备状态。"
            command = make_command(text, scope.snapshot.profile)
            if command is None:
                return "请给出16到30度的空调温度或0到100的座椅位置百分比，也可以请求恢复已保存的设置。"
            self._pending_command = (scope.generation, monotonic() + 30, command)
            target = (f"空调温度调到{command.value:g}度" if command.setting == "cabin_temperature_c"
                      else f"座椅位置调到百分之{command.value:g}")
            return f"要把{target}吗？请说确认调节或取消调节。"

    def answer(self, question, *, upstream=None, emotion=None, scope=None, cancelled=None):
        if not isinstance(question, str) or not 0 < len(question.strip()) <= 200:
            raise ValueError("Enter a question between 1 and 200 characters")
        intent = question_intent(question)
        if self._closed and self._report:
            return self._closed_answer(question, intent, emotion, scope, cancelled)
        if scope is None:
            scope = self.capture_question(self._owner)

        def active():
            return self.question_current(scope) and not (cancelled and cancelled())

        discarded = {"text": "", "source": "discarded", "tone": "neutral"}
        if not active():
            return discarded
        snapshot = scope.snapshot
        if intent != "control":
            self._pending_command = None
        if intent == "control":
            text = self._vehicle_answer(question, scope, active)
            return {"text": format_reply(text, "neutral", snapshot.source), "source": "local",
                    "tone": "neutral"} if active() else discarded
        emotion = turn_emotion(question, emotion)
        personal = self._personalized(question, emotion, closed=False, active=active)
        if personal is not None:
            return personal if active() else discarded
        result = self._driver_answer(question, intent, snapshot, scope, active, upstream, emotion)
        return self._style(result, question, emotion) if active() else discarded

    def _driver_answer(self, question, intent, snapshot, scope, active, upstream, emotion):
        discarded = {"text": "", "source": "discarded", "tone": "neutral"}
        if intent == "upstream" and upstream is None and self.vehicle is not None:
            vehicle = read_vehicle(self.vehicle)
            upstream = {"road_condition": vehicle.road_condition, "navigation_hint": vehicle.navigation_hint}
        if snapshot.session.user_id is None and self.cancel_dialogue is not None:
            return {"text": "当前尚未确认驾驶员身份。", "source": "local", "tone": "neutral"}
        if intent == "review":
            if not snapshot.profile or not snapshot.session.user_id:
                return {"text": "当前尚未确认驾驶员身份。", "source": "local", "tone": "neutral"}
            answer = self._review_answer(question, emotion)
            return answer if active() else discarded
        context = build_context(self.memory, snapshot=snapshot, frames=scope.frames)
        personal = None if intent in ("control", "current_blinks") else profile_answer(
            question, snapshot.profile, context)
        if not personal and intent is None and self._intent_grant is not None:
            def allow_intent():
                return active() and self._risk == 0 and self._intent_grant == snapshot.session.session_id

            if allow_intent():
                label = self.cloud.client.classify(question, permitted=allow_intent)
                if not active():
                    return discarded
                if label == "review":
                    answer = self._review_answer(question, emotion)
                    return answer if active() else discarded
                if label == "control":
                    return {"text": "请明确要调节的设备和值。", "source": "local", "tone": "neutral"}
                if label in INTENT_QUESTIONS:
                    question = INTENT_QUESTIONS[label]
                    personal = profile_answer(question, snapshot.profile, context)
                elif label == "unsupported":
                    return {"text": "目前只能回答驾驶状态、行程记录和个人设置相关问题。",
                            "source": "local", "tone": "neutral"}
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
        self.ended_at = time()
        self.revoke_cloud()
        snapshot = self.memory.snapshot
        if snapshot and snapshot.profile and snapshot.session.user_id == self._owner:
            self._report_scope = QuestionScope(snapshot, (), self._generation)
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
            records = db.execute("""
                SELECT e.episode_key, e.metrics_json, s.user_id FROM memory_episodes AS e
                JOIN memory_sessions AS s ON s.session_id=e.session_id
                WHERE s.trip_id=? AND e.kind='detected'
                ORDER BY e.level
            """, (self.memory.store.trip_id,)).fetchall()
        by_id = {key: (json.loads(metrics), user_id) for key, metrics, user_id in records}
        if by_id.keys() != {event["event_id"] for event in events}:
            raise RuntimeError("Risk archive and driver memory totals disagree")
        for number, event in enumerate(events, 1):
            details, user_id = by_id[event["event_id"]]
            event.update(report_number=number, user_id=user_id)
            event["start_sec"] = round(event["opened_at"] - self.first_at, 3)
            event["end_sec"] = round(event["ended_at"] - self.first_at, 3) if event["ended_at"] is not None else None
            basis = details.get("decision_basis")
            if basis:
                event["decision_basis"] = basis
        levels = dict(Counter(event["peak_level"] for event in events))
        if risk_source is None:
            risk_source = self.risk_source or ("模拟感知输入" if self.memory.source == "synthetic" else "本地录像感知")
        valid_gaze = sum(self.gaze_zones.values())
        ahead = self.gaze_zones["road_ahead"]
        report = {
            "started_at": self.started_at, "ended_at": self.ended_at or time(),
            "driver_names": dict(self.driver_names), "fatigue_stats": self._fatigue_stats(),
            "gaze_stats": {"valid_frames": valid_gaze, "road_ahead_frames": ahead,
                           "off_road_frames": valid_gaze - ahead, "zone_frames": dict(self.gaze_zones)},
            "event_counts_by_type": dict(Counter(event["type"] for event in events)),
            "ai_report": (self._report or {}).get("ai_report"),
            "decision": "yf.RiskDecision", "risk_source": risk_source, "trip_id": self.memory.store.trip_id,
            "risk_evidence": self.memory.source, "audio_mode": playback,
            "duration_sec": 0 if self.first_at is None else round(self.last_at - self.first_at, 6),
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
        if answers:
            report["answer_owner"] = self._owner
        self._write_report(report)
        self._report = report
        self._preview = None
        return report

    def save_report_answers(self, answers):
        if self._report is None:
            raise RuntimeError("No trip report")
        self._report["answers"] = list(answers)
        self._report["answer_owner"] = self._owner
        self._write_report(self._report)

    def preview_report(self, user_id):
        """Only the last verified driver may preview their own closed segments."""
        self._preview = None
        if (not self._closed or not self._report or not self.cloud or not user_id
                or user_id != self._owner or self._risk != 0 or not self._parking_confirmed()):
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
        self._report["summary_owner"] = self._owner
        self._write_report(self._report)
        return summary

    def _write_report(self, report):
        path = self.directory / "trip_report.json"
        if path.is_file() and not report.get("redacted"):
            try:
                previous = json.loads(path.read_text(encoding="utf-8-sig"))
            except (ValueError, RecursionError):
                previous = None
            if isinstance(previous, dict) and previous.get("trip_id") == report["trip_id"] and previous.get("ai_report"):
                report["ai_report"] = previous["ai_report"]
        write_report(self.directory, report)


def write_report(directory, report):
    if report.get("redacted"):
        lines = ["# SmartDMS · 驾驶报告", "", "已移除其他驾驶员的数据。仅保留剩余事件和播报记录。"]
    else:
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
            "", "## 风险事件", "", "| ID | 类型 | 最高等级 | 起始秒 | 结束秒 | 结案原因 | 判断依据 |",
            "| --- | --- | ---: | ---: | ---: | --- | --- |",
        ]
    if report.get("redacted"):
        lines.extend(["", "## 风险事件", "", "| ID | 类型 | 最高等级 | 起始秒 | 结束秒 | 结案原因 | 判断依据 |",
                      "| --- | --- | ---: | ---: | ---: | --- | --- |"])
    for index, event in enumerate(report["episodes"], 1):
        basis = explain_basis({**event, "level": event["peak_level"]})
        end = f"{event['end_sec']:.3f}" if event["end_sec"] is not None else "未结案"
        lines.append(f"| {index} · {event['event_id']} | {event['type']} | {event['peak_level']} | "
                     f"{event['start_sec']:.3f} | {end} | {event['end_reason']} | {basis} |")
    if report["answers"]:
        lines.extend(["", "## 驾驶员问答", ""])
        for item in report["answers"]:
            tone = item.get("tone", "neutral")
            label = item["source"] if tone == "neutral" else f"{item['source']} · {tone}"
            lines.append(f"- [{label}] {item['text']}")
    if "deepseek_summary" in report:
        lines.extend(["", "## DeepSeek 摘要", "", report["deepseek_summary"] or "云端摘要不可用，本地统计已保存。"])
    (directory / "trip_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / "trip_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
