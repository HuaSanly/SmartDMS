"""Session binding, bounded frame memory, and per-driver calibration."""
from collections import deque
from dataclasses import dataclass

from identity.contracts import DriverProfile, DrivingSession
from identity.service import IdentityResult
from .baseline import Baseline, BaselineLearner, LearningPolicy, METRICS
from .repository import Episode, MemoryStore, SOURCES
from .state import FrameObservations, number


@dataclass(frozen=True)
class Snapshot:
    session: DrivingSession
    profile: DriverProfile | None
    baseline: Baseline | None
    source: str
    frame: FrameObservations
    risk_level: int | None


class DriverMemory:
    """One instance per stream. Bind only to a verified identity on each frame."""

    def __init__(self, store: MemoryStore, *, source: str, policy: LearningPolicy | None = None,
                 horizon_sec: float = 30, max_frames: int = 900):
        if (source not in SOURCES or number(horizon_sec, 0) is None or horizon_sec <= 0
                or type(max_frames) is not int or max_frames < 1):
            raise ValueError("Invalid stream source or rolling memory bounds")
        self.store = store
        self.source = source
        self.horizon_sec = horizon_sec
        self.frames = deque(maxlen=max_frames)
        self.learner = BaselineLearner(policy or LearningPolicy())
        self.session = None
        self.snapshot = None
        self.baseline = None
        self.last_at = None

    def _seed(self, profile):
        cal = profile.calibration
        limits = ((.10, .60), (.02, .70), (-180, 180), (-180, 180), (0, 60))
        values = {key: number(getattr(cal, key), *bounds) for key, bounds in zip(METRICS, limits)}
        if cal.source != self.source or any(v is None for v in values.values()):
            return None
        return Baseline(values, values.copy(), {}, 0, 0, 0., self.source)

    def ingest(self, frame: FrameObservations, identity: IdentityResult | None, *,
               calibration_approved: bool = False, risk_level: int | None = None, geometry=False) -> Snapshot:
        now = frame.timestamp
        if number(now, 0) is None or (self.last_at is not None and now <= self.last_at):
            raise ValueError("Frame times must be finite and strictly increasing per stream")
        if risk_level is not None and (type(risk_level) is not int or risk_level not in (0, 1, 2)):
            raise ValueError("Risk level must be absent or an integer 0–2")
        profile = identity.profile if identity and identity.status == "matched" else None
        user_id = profile.user_id if profile else None
        if profile and not user_id.strip():
            raise ValueError("Verified profiles must have a nonempty driver ID")
        if not self.session or self.session.user_id != user_id:
            baseline = self.store.load_baseline(user_id, self.source)
            if baseline and baseline.updated_at > now:
                raise ValueError("Replay predates this driver's stored baseline; use a fresh database")
            new_session = self.store.transition(self.session, user_id, now, self.source)
            self.session = new_session
            self.baseline = baseline or (self._seed(profile) if profile else None)
            self.frames.clear()
            self.learner.reset()

        if profile:
            candidate = self.learner.observe(frame, calibration_approved, risk_level, self.source, self.baseline,
                                             geometry=geometry, calibration=profile.calibration)
            if candidate:
                if self.store.save_baseline(self.session, candidate):
                    self.baseline = candidate
                else:
                    self.baseline = self.store.load_baseline(user_id, self.source) or self._seed(profile)
                    if self.baseline and self.baseline.updated_at > now:
                        raise ValueError("A concurrent baseline update is ahead of this stream")

        self.last_at = now
        self.frames.append(frame)
        while now-self.frames[0].timestamp > self.horizon_sec:
            self.frames.popleft()
        self.snapshot = Snapshot(self.session, profile, self.baseline, self.source, frame, risk_level)
        return self.snapshot

    def recent(self) -> tuple[FrameObservations, ...]:
        return tuple(self.frames)

    def record(self, episode: Episode) -> bool:
        if (self.snapshot is None or number(episode.event.timestamp, self.session.started_at,
                                             self.snapshot.frame.timestamp) is None):
            raise ValueError("An episode requires a time within the active session")
        return self.store.record(self.session, episode)

    def finish(self) -> None:
        if self.session is not None:
            self.store.finish(self.session, self.last_at)
        self.session = self.snapshot = self.baseline = None
        self.frames.clear()
        self.learner.reset()
