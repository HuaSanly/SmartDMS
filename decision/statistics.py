"""只保留时间、开合状态和事件，不保存图像、关键点或上游状态字典。"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from math import isfinite
from numbers import Real

from .config import BEHAVIOR, EPS, HISTORY, MINUTE, SHORT, FatigueConfig


def number(value):
    if isinstance(value, Real) and not isinstance(value, bool) and isfinite(value):
        return float(value)
    return None


def profile_value(profile, key):
    return profile.get(key) if isinstance(profile, Mapping) else getattr(profile, key, None)


def eye_sample(state, cfg: FatigueConfig) -> tuple[bool | None, float | None]:
    """优先取完成同帧遮挡修正的眼部状态，俯角向下为正。"""
    head = state.get("head") or {}
    if state.get("phase") == "no_driver" or not head.get("detected", True):
        return None, None
    obs = state.get("behavior_observation") or {}
    eye = state.get("eye_gaze") or {}
    face = obs.get("face_actions") or {}
    hint = obs.get("occlusion_hint") or {}
    angles = head.get("euler_angles") or {}
    yaw = number(angles.get("yaw"))
    pitch = number(angles.get("pitch"))
    down = number((obs.get("orientation") or {}).get("head_pitch_delta_deg"))
    if down is None and pitch is not None:
        base = number(profile_value(state.get("profile"), "pitch_base"))
        base = cfg.pitch_base if base is None else base
        down = cfg.pitch_sign * ((pitch - base + 180) % 360 - 180)
    closed = eye.get("eyes_closed", face.get("eyes_closed"))
    if (not isinstance(closed, bool) or eye.get("eye_occluded") or face.get("eyes_blocked")
            or face.get("tilted_drinking") or hint.get("left_eye") or hint.get("right_eye")
            or (yaw is not None and abs(yaw) > cfg.max_abs_yaw_deg)
            or (pitch is not None and abs(pitch) > cfg.max_abs_pitch_deg)):
        return None, down
    return closed, down


class EyeWindow:
    """闭眼事件使用实际连续样本，时间占比沿用 EyeState 的相邻帧中点口径。"""

    def __init__(self, cfg: FatigueConfig):
        self.cfg = cfg
        self.previous: tuple[float, bool] | None = None
        self.segments: deque[tuple[float, float, bool]] = deque()
        self.closures: deque[tuple[float, float, int]] = deque()
        self.episode = 0
        self.reopened = True
        self.down_start: float | None = None
        self.nod_ready = False
        self.nods: deque[float] = deque()
        self.overlap = 0.0

    def _append(self, start, end, closed):
        if end <= start:
            return
        if self.segments and self.segments[-1][1:] == (start, closed):
            start = self.segments.pop()[0]
        self.segments.append((start, end, closed))

    def _nod(self, now, pitch, closure):
        cfg = self.cfg
        self.overlap = 0.0
        if pitch is None or closure is None:
            self.down_start = None
        elif self.down_start is None and pitch >= cfg.down_enter_deg:
            self.down_start = now
            self.nod_ready = False
        if self.down_start is None:
            return
        duration = now - self.down_start
        if pitch < cfg.down_exit_deg:
            if self.nod_ready and cfg.down_min_sec - EPS <= duration <= cfg.nod_return_sec + EPS:
                self.nods.append(now)
            self.down_start = None
        else:
            overlap = min(duration, closure)
            if overlap + EPS >= cfg.closure_sec[0]:
                self.nod_ready = True
            if duration + EPS >= cfg.down_min_sec:
                self.overlap = overlap

    def update(self, now, closed, pitch):
        cfg = self.cfg
        prev = self.previous
        if prev is None or now - prev[0] > cfg.max_gap_sec + EPS:
            self.down_start = None
            prev = None
        if closed is not None and prev:
            start, was_closed = prev
            if was_closed != closed:
                middle = (start + now) / 2
                self._append(start, middle, was_closed)
                start = middle
            self._append(start, now, closed)
        self.previous = (now, closed) if closed is not None else None

        current = None if closed is None else 0.0
        if closed is False:
            self.reopened = True
        if closed:
            # 未知帧打断持续时间，但在确认睁眼前，两段闭眼不能算成两次独立事件。
            if self.reopened:
                self.episode += 1
                self.reopened = False
            start = self.closures.pop()[0] if prev and prev[1] else now
            self.closures.append((start, now, self.episode))
            current = now - start
        self._nod(now, pitch, current)

        cutoff = now - MINUTE
        for queue in (self.segments, self.closures):
            while queue and queue[0][1] <= cutoff + EPS:
                queue.popleft()
        while self.nods and self.nods[0] <= cutoff + EPS:
            self.nods.popleft()

        observed = closed_time = long_time = 0.0
        for start, end, is_closed in self.segments:
            duration = end - max(start, cutoff)
            observed += duration
            if is_closed:
                closed_time += duration
                if end - start + EPS >= cfg.closure_sec[0]:
                    long_time += duration

        _, abnormal, mild, moderate, _ = cfg.closure_sec
        recent = [(end - start, key) for start, end, key in self.closures if end > now - SHORT + EPS]
        durations = [(end - start, key) for start, end, key in self.closures]
        known = closed is not None or observed > 0 or bool(durations)

        def count(samples, threshold):
            return len({key for d, key in samples if d + EPS >= threshold}) if known else None

        return observed, {
            "current_eye_closure_sec": current,
            "max_eye_closure_sec_10s": max((d for d, _ in recent), default=0.0) if known else None,
            "perclos_60s": closed_time / observed if observed else None,
            "long_closure_ratio_60s": long_time / observed if observed else None,
            "long_closure_count_60s": count(durations, abnormal),
            "mild_closure_count_60s": count(durations, mild),
            "moderate_closure_count_10s": count(recent, moderate),
            "drowsy_nod_count_60s": len(self.nods) if pitch is not None or self.nods else None,
            "down_closed_sec": self.overlap if pitch is not None and closed is not None else None,
        }


class BehaviorCounts:
    """只在已确认事件首次出现时计数，held 期间不会重新计数。"""

    def __init__(self):
        self.times = {"yawning": deque(), "eye_rubbing": deque()}
        self.active: set[str] = set()

    def update(self, now, state):
        obs = state.get("behavior_observation") or {}
        available = (obs.get("state", "observed") == "observed"
                     and state.get("behaviors") is not None and state.get("phase") != "no_driver"
                     and (state.get("head") or {}).get("detected", True))
        observed = obs.get("observed_labels", self.times)
        unsupported = obs.get("unsupported_labels", ())
        held = set(obs.get("held_labels", ()))
        labels = {item["label"] for item in state.get("behaviors") or []}
        counts, missing = {}, []
        for label, times in self.times.items():
            while times and times[0] <= now - BEHAVIOR + EPS:
                times.popleft()
            usable = available and label not in unsupported and label in observed
            if not usable:
                missing.append(label)
            elif label not in held:
                if label not in labels:
                    self.active.discard(label)
                elif label not in self.active:
                    times.append(now)
                    self.active.add(label)
            counts[label] = len(times) if usable or times else None
        return counts, missing


class History:
    """按有效采样间隔累计最近五分钟各等级时长和时间加权均分。"""

    def __init__(self):
        self.intervals = deque()
        self.duration = [0.0] * 4
        self.weighted = 0.0
        self.previous = None

    def update(self, now, level, score, continuous):
        if continuous and self.previous and score is not None and level >= 0:
            start, old_level, old_score = self.previous
            if now > start:
                self.intervals.append((start, now, old_level, old_score))
                self.duration[old_level] += now - start
                self.weighted += old_score * (now - start)
        self.previous = (now, level, score) if level >= 0 and score is not None else None
        cutoff = now - HISTORY
        while self.intervals and self.intervals[0][0] < cutoff:
            start, end, old_level, old_score = self.intervals.popleft()
            expired = min(end, cutoff) - start
            self.duration[old_level] -= expired
            self.weighted -= old_score * expired
            if end > cutoff:
                self.intervals.appendleft((cutoff, end, old_level, old_score))
        total = sum(self.duration)
        return {
            "mean_score_300s": round(self.weighted / total, 3) if total > EPS else None,
            "level_seconds_300s": [round(max(0, t), 3) for t in self.duration],
        }
