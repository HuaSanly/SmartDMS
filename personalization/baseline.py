"""Explicit, provenance-isolated baseline calibration and bounded updates."""
from dataclasses import dataclass
from statistics import median

from .state import FrameObservations, number

METRICS = ("ear_base", "mar_base", "pitch_base", "yaw_base", "blink_rate_base")


@dataclass(frozen=True)
class LearningPolicy:
    min_samples: int = 5
    min_seconds: float = 4.0
    max_gap: float = 1.5
    min_sample_interval: float = .10
    min_confidence: float = .8
    max_pose_deg: float = 12.0
    max_perclos: float = .15
    max_eye_closed_probability: float = .25
    max_yawn_probability: float = .25
    update_interval: float = 60.0
    update_weight: float = .25
    max_step: tuple[float, ...] = (.015, .02, 2., 2., 2.)
    max_total_drift: tuple[float, ...] = (.05, .08, 6., 6., 8.)
    max_mad: tuple[float, ...] = (.025, .035, 3., 3., 4.)

    def __post_init__(self):
        positive = (self.min_seconds, self.max_gap, self.min_sample_interval, self.update_interval,
                    self.max_pose_deg, *self.max_step, *self.max_total_drift, *self.max_mad)
        probabilities = (self.min_confidence, self.max_perclos, self.max_eye_closed_probability,
                         self.max_yawn_probability, self.update_weight)
        if (type(self.min_samples) is not int or self.min_samples < 3
                or any(len(v) != len(METRICS) for v in (self.max_step, self.max_total_drift, self.max_mad))
                or any(number(v, 0) is None or v == 0 for v in positive)
                or any(number(v, 0, 1) is None or v == 0 for v in probabilities)):
            raise ValueError("Invalid baseline learning policy")


@dataclass(frozen=True)
class Baseline:
    values: dict[str, float]
    anchor: dict[str, float]
    mad: dict[str, float]
    sample_count: int
    revision: int
    updated_at: float
    source: str


class BaselineLearner:
    """Feed only operator-approved, alert-free samples from the active driver session."""

    def __init__(self, policy: LearningPolicy):
        self.policy = policy
        self.samples = []

    def reset(self):
        self.samples.clear()

    def _values(self, frame: FrameObservations, approved: bool, risk_level: int | None, *, geometry=False):
        p = self.policy
        required = (frame.head, frame.eyes, frame.gaze, frame.fatigue, frame.behaviors)
        if (approved is not True or type(risk_level) is not int or risk_level != 0
                or any(o.validity != "valid" or o.value is None for o in required)):
            return None
        # The geometric trackers supply explicit visibility and gaze quality, rather than classifier probabilities.
        if not geometry and any(number(o.confidence, p.min_confidence, 1) is None for o in required):
            return None
        head, eyes, gaze, fatigue, behaviors = (o.value for o in required)
        if (behaviors or gaze.target not in ("forward", "road")
                or fatigue.fatigued is not False or fatigue.distracted is not False
                or any(number(v, -p.max_pose_deg, p.max_pose_deg) is None for v in (head.pitch, head.yaw, head.roll))
                or number(eyes.perclos, 0, p.max_perclos) is None
                or (not geometry and number(fatigue.eye_closed_probability, 0, p.max_eye_closed_probability) is None)
                or (not geometry and number(fatigue.yawn_probability, 0, p.max_yawn_probability) is None)
                or number(eyes.ear, .10, .60) is None or number(eyes.mar, .02, .70) is None
                or number(eyes.blink_rate, 0, 60) is None or (geometry and not eyes.blink_rate)):
            return None
        return (eyes.ear, eyes.mar, head.pitch, head.yaw, eyes.blink_rate)

    def observe(self, frame, approved, risk_level, source, previous: Baseline | None, *, geometry=False,
                calibration=None) -> Baseline | None:
        p = self.policy
        values = self._values(frame, approved, risk_level, geometry=geometry)
        if values is None or (previous and frame.timestamp - previous.updated_at < p.update_interval):
            self.reset()
            return None
        if self.samples and frame.timestamp - self.samples[-1][0] > p.max_gap:
            self.reset()
        if self.samples and frame.timestamp-self.samples[-1][0] < p.min_sample_interval:
            return None
        self.samples.append((frame.timestamp, values))
        # Bound the window even when frames arrive faster than the minimum duration.
        while len(self.samples) > max(2, p.min_samples) and frame.timestamp-self.samples[1][0] >= p.min_seconds:
            self.samples.pop(0)
        if len(self.samples) < p.min_samples or frame.timestamp-self.samples[0][0] < p.min_seconds:
            return None
        matrix = [v for _, v in self.samples]
        self.reset()
        center = [median(col) for col in zip(*matrix)]
        mad = [median(abs(v-c) for v in col) for c, col in zip(center, zip(*matrix))]
        if any(m > limit for m, limit in zip(mad, p.max_mad)):
            return None
        estimated = dict(zip(METRICS, center))
        anchor = previous.anchor if previous else estimated.copy()
        if previous is None and calibration and calibration.source == source:
            for key in METRICS:
                value = number(getattr(calibration, key))
                if value is not None:
                    anchor[key] = value
                    estimated[key] = value
        if previous:
            for key, max_step, drift in zip(METRICS, p.max_step, p.max_total_drift):
                delta = (estimated[key]-previous.values[key])*p.update_weight
                value = previous.values[key]+max(-max_step, min(max_step, delta))
                estimated[key] = max(anchor[key]-drift, min(anchor[key]+drift, value))
        return Baseline(estimated, anchor, dict(zip(METRICS, mad)), len(matrix),
                        previous.revision+1 if previous else 1, frame.timestamp, source)
