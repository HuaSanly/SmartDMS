"""Transport contracts for the next phases; no calibration or session logic."""
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class Calibration:
    ear_base: float | None = None
    mar_base: float | None = None
    pitch_base: float | None = None
    yaw_base: float | None = None
    blink_rate_base: float | None = None
    source: str = "unavailable"
    version: str | None = None


@dataclass(frozen=True)
class DriverProfile:
    user_id: str
    name: str | None = None
    voice_style: str | None = None
    calibration: Calibration = field(default_factory=Calibration)
    extra_params: dict[str, Any] = field(default_factory=dict)
    seat_position_pct: float | None = None
    cabin_temperature_c: float | None = None

    def as_pipeline_mapping(self) -> dict:
        data = asdict(self)
        data.update(data.pop("calibration"))
        data["calibration_source"] = data.pop("source")
        data["calibration_version"] = data.pop("version")
        data["is_registered"] = True
        return data


@dataclass(frozen=True)
class DrivingSession:
    session_id: str
    user_id: str | None
    started_at: float
    ended_at: float | None = None


@dataclass(frozen=True)
class HistoricalEvent:
    event_id: str
    session_id: str
    event_type: str
    level: int
    timestamp: float
    metrics: dict[str, Any] = field(default_factory=dict)


class ProfileRepository(Protocol):
    def register(self, profile: DriverProfile, template_id: str, templates: list[np.ndarray], *,
                 replace: bool = False) -> None: ...

    def gallery(self, template_id: str) -> list[tuple[DriverProfile, np.ndarray]]: ...
