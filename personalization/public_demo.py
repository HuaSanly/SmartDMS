"""Assemble the existing driver services for the opt-in public video demo."""
from collections import Counter

from identity import DriverProfile, FaceEncoder, IdentityService, SQLiteIdentityRepository
from identity.__main__ import read_image
from interaction.deepseek import DeepSeekAnswers, DeepSeekClient, local_api_key
from .context import build_context
from .pipeline_adapter import DriverPipelineAdapter
from .run_trip import finalize_report
from .trip import DriverTrip
from .trip_audit import latency_summary, trip_report


class PublicDriverDemo:
    def __init__(self, *, directory, models, registration_images, identity_db, questions, use_cloud):
        self.directory = directory
        self.questions = questions
        self.cloud = None
        if use_cloud:
            key = local_api_key()
            if not key:
                raise ValueError("Set DEEPSEEK_API_KEY in the local .env before enabling DeepSeek")
            self.cloud = DeepSeekAnswers(DeepSeekClient(key))
        encoder = FaceEncoder(models)
        directory.mkdir(parents=True, exist_ok=False)
        gallery = SQLiteIdentityRepository(identity_db or directory / "enrollment.sqlite3")
        self.identity = IdentityService(encoder, gallery)
        if registration_images:
            self.identity.register(DriverProfile("D-01", voice_style="warm"),
                                   (read_image(path) for path in registration_images))
        self.memory_path = directory / "trip.sqlite3"
        self.trip = DriverTrip(self.memory_path, source="synthetic")
        self.bridge = DriverPipelineAdapter(self.trip)
        self.first_timestamp = None
        self.frames = 0
        self.statuses = Counter()
        self.profiles = Counter()
        self.profile_examples = {}
        self.model_latencies = []
        self.pipeline_latencies = []

    def before_frame(self, frame, timestamp):
        result = self.identity.recognize(frame)
        self.statuses[result.status] += 1
        self.model_latencies.append(result.model_match_ms)
        profile = self.bridge.before_frame(result, timestamp)
        phase = "monitoring" if profile else "no_driver" if result.status == "no_face" else "identifying"
        return phase, profile

    def after_frame(self, state, *, behavior_ran, decision_ran):
        snapshot, _ = self.bridge.after_frame(state, behavior_ran=behavior_ran, decision_ran=decision_ran)
        # A simulated navigation hint is used for the opted-in demo Q&A only.
        state["driver_information"] = {"navigation_hint": "service_area_ahead"}
        if snapshot.profile is not None:
            profile = state["profile"]
            driver_id = snapshot.profile.user_id
            self.profiles[driver_id] += 1
            self.profile_examples.setdefault(driver_id, {
                "voice_style": profile.get("voice_style"),
                "calibration_source": profile.get("calibration_source"),
                "has_ear_baseline": profile.get("ear_base") is not None,
            })
        self.frames += 1
        if self.first_timestamp is None:
            self.first_timestamp = state["timestamp"]
        self.last_state = state

    def observe_pipeline_time(self, state):
        self.pipeline_latencies.append(state["latency_ms"]["total"])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        answers, sources = [], []
        try:
            if self.frames and exc_type is None:
                context = build_context(self.trip.memory)
                for question in self.questions:
                    if self.cloud is None:
                        answers.append(self.bridge.answer(question))
                        sources.append("local")
                    else:
                        result = self.cloud.answer_result(
                            question, context, upstream=self.last_state["driver_information"])
                        answers.append(result.text)
                        sources.append(result.source)
        finally:
            self.trip.close()
        if not self.frames:
            return
        report = trip_report(self.memory_path)
        report.update(
            perception_source="公共 pipeline，本地录像与实际 YuNet/SFace",
            risk_source="模拟 Decision 事件", risk_evidence="synthetic",
            audio_mode="内存记录器（不播放）", frames=self.frames,
            timestamp_origin=self.first_timestamp,
            duration_sec=self.last_state["timestamp"] - self.first_timestamp,
            identity_statuses=dict(self.statuses),
            verified_profile_frames=dict(self.profiles), profile_examples=self.profile_examples,
            model_match_ms=latency_summary(self.model_latencies),
            pipeline_ms=latency_summary(self.pipeline_latencies),
            answers=answers, answer_sources=sources,
        )
        finalize_report(self.directory, report, self.cloud if exc_type is None else None)
