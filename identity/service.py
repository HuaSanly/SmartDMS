"""Single-frame identity decisions and explicit registration."""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Iterable

import cv2
import numpy as np

from .contracts import DriverProfile, ProfileRepository
from .model import FaceEncoder, FaceObservation, MARGIN, TEMPLATE_ID, THRESHOLD, embedding_is_valid


@dataclass(frozen=True)
class Candidate:
    user_id: str
    score: float


@dataclass(frozen=True)
class IdentityResult:
    status: str
    profile: DriverProfile | None
    candidates: tuple[Candidate, ...]
    face_count: int
    model_match_ms: float
    repository_ms: float = 0.0


class RegistrationError(ValueError):
    def __init__(self, sample_index: int, status: str):
        self.sample_index = sample_index
        self.status = status
        super().__init__(f"Registration sample {sample_index} failed: {status}")


def rank_templates(encoder, query, entries):
    """Compare at most once per template, keeping the highest score per driver."""
    best = {}
    for user_id, template in entries:
        score = encoder.cosine(query, template)
        if not isfinite(score):
            raise ValueError("Non-finite similarity")
        if user_id not in best or score > best[user_id]:
            best[user_id] = score
    return tuple(Candidate(user_id, score) for user_id, score in
                 sorted(best.items(), key=lambda item: (-item[1], item[0])))


def decide(candidates, threshold=THRESHOLD, margin=MARGIN):
    if not candidates:
        return "empty_gallery"
    if candidates[0].score < threshold:
        return "low_similarity"
    if len(candidates) > 1 and candidates[0].score - candidates[1].score < margin:
        return "ambiguous_match"
    return "matched"


# Detection / embedding errors must retry before committing to a guest.
GUEST_STATUSES = frozenset({"low_similarity", "empty_gallery", "ambiguous_match", "anonymous"})


class IdentityService:
    def __init__(self, encoder: FaceEncoder, repository: ProfileRepository, *,
                 threshold: float = THRESHOLD, margin: float = MARGIN):
        if not -1 <= threshold <= 1 or not 0 <= margin <= 2:
            raise ValueError("Threshold must be in [-1, 1] and margin in [0, 2]")
        self.encoder = encoder
        self.repository = repository
        self.threshold = threshold
        self.margin = margin

    def register(self, profile: DriverProfile, samples: Iterable[np.ndarray], *, replace=False):
        templates = []
        for i, frame in enumerate(samples, 1):
            observation = self.encoder.analyze(frame)
            if observation.embedding is None:
                raise RegistrationError(i, observation.status)
            templates.append(observation.embedding)
        if not templates:
            raise ValueError("At least one registration sample is required")
        self.repository.register(profile, TEMPLATE_ID, templates, replace=replace)
        return len(templates)

    def recognize_observation(self, observation: FaceObservation) -> IdentityResult:
        count = len(observation.faces)
        if observation.embedding is None:
            return IdentityResult(observation.status, None, (), count, observation.elapsed_ms)
        start = perf_counter()
        gallery = self.repository.gallery(TEMPLATE_ID)
        repository_ms = (perf_counter()-start)*1000
        start = perf_counter()
        try:
            if not embedding_is_valid(observation.embedding):
                raise ValueError("Invalid query embedding")
            candidates = rank_templates(
                self.encoder, observation.embedding, ((p.user_id, v) for p, v in gallery))
            status = decide(candidates, self.threshold, self.margin)
        except (ValueError, ArithmeticError, cv2.error):
            status, candidates = "matching_failed", ()
        profile = None
        if status == "matched":
            profile = next(p for p, _ in gallery if p.user_id == candidates[0].user_id)
        return IdentityResult(status, profile, candidates, count,
                              observation.elapsed_ms+(perf_counter()-start)*1000, repository_ms)

    def recognize(self, frame, *, target_bbox=None) -> IdentityResult:
        if target_bbox is None:
            return self.recognize_observation(self.encoder.analyze(frame))
        return self.recognize_observation(self.encoder.analyze(frame, target_bbox=target_bbox))

    def identify(self, frame) -> dict | None:
        """Existing SmartDMS-style profile mapping; call recognize() for diagnostics."""
        profile = self.recognize(frame).profile
        return profile.as_pipeline_mapping() if profile else None
