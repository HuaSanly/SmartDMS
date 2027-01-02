"""Vehicle boundary. Only a connected adapter can confirm a physical change."""
from dataclasses import dataclass
from math import isfinite
import re
from typing import Protocol
from uuid import uuid4

from utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class VehicleState:
    parked: bool | None = None
    road_condition: str | None = None
    navigation_hint: str | None = None


@dataclass(frozen=True)
class VehicleCommand:
    request_id: str
    user_id: str
    setting: str
    value: float


class VehicleAdapter(Protocol):
    def read_state(self) -> VehicleState:
        """Return current vehicle signals. Missing or stale parking data must be None."""
        ...

    def apply_parked(self, command: VehicleCommand) -> bool:
        """Atomically check parking, driver and device limits. Return True only after acknowledgment."""
        ...


def read_vehicle(adapter):
    if adapter is not None:
        try:
            state = adapter.read_state()
            if isinstance(state, VehicleState):
                return state
        except Exception:
            logger.warning("车机状态暂时不可用")
    return VehicleState()


def requested_setting(question, profile):
    """Accept only explicit setpoints or a request to restore a saved preference."""
    text = "".join(question.split()).strip("。！？,.!?")
    match = re.fullmatch(r"(?:请|帮我|请帮我)?(?:把)?(空调|座椅)(?:温度|位置)?"
                         r"(?:调到|调成|设为|设置为)(?:百分之)?(\d+(?:\.\d+)?)(度|摄氏度|%|％)?", text)
    if match:
        device, raw, unit = match.groups()
        value = float(raw)
        if device == "空调" and unit in ("度", "摄氏度", None):
            return "cabin_temperature_c", value
        if device == "座椅" and (unit in ("%", "％") or "百分之" in text):
            return "seat_position_pct", value
    if text in ("恢复我的座椅设置", "恢复座椅设置"):
        return "seat_position_pct", profile.seat_position_pct
    if text in ("恢复我的空调设置", "恢复空调设置"):
        return "cabin_temperature_c", profile.cabin_temperature_c
    return None


def make_command(question, profile):
    setting = requested_setting(question, profile)
    if setting is None:
        return None
    key, value = setting
    if type(value) not in (int, float) or not isfinite(value):
        return None
    if key == "seat_position_pct" and not 0 <= value <= 100:
        return None
    if key == "cabin_temperature_c" and not 16 <= value <= 30:
        return None
    return VehicleCommand(uuid4().hex, profile.user_id, key, value)
