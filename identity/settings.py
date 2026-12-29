"""Validate edits to an existing driver's locally stored settings."""
from collections.abc import Mapping
from dataclasses import asdict, replace
from math import isfinite


BASELINE_SETTINGS = ("ear_base", "blink_rate_base")
PROFILE_SETTINGS = ("voice_style", "seat_position_pct", "cabin_temperature_c")
SETTINGS = (*BASELINE_SETTINGS, *PROFILE_SETTINGS)
CALIBRATION_SOURCES = ("perception", "synthetic")


def _validated_value(key, value):
    if value is None:
        return None
    if key == "voice_style":
        if not isinstance(value, str) or not value.strip():
            raise ValueError("voice_style must be a nonempty string or null")
        return value.strip()
    message = f"{key} must be a finite number or null"
    if type(value) not in (int, float):
        raise ValueError(message)
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not isfinite(value):
        raise ValueError(message)
    if key == "ear_base" and not 0 < value <= 2:
        raise ValueError("ear_base must be greater than 0 and at most 2")
    if key == "blink_rate_base" and value <= 0:
        raise ValueError("blink_rate_base must be greater than 0 blinks/minute")
    if key == "seat_position_pct" and not 0 <= value <= 100:
        raise ValueError("seat_position_pct must be between 0 and 100")
    return value


def apply_settings(profile, changes: Mapping, *, calibration_source=None):
    if not changes or set(changes) - set(SETTINGS):
        raise ValueError("Provide at least one supported driver setting")
    updates = {key: _validated_value(key, value) for key, value in changes.items()}
    baseline = {key: updates.pop(key) for key in BASELINE_SETTINGS if key in updates}
    calibration = profile.calibration
    if calibration_source is not None and (not baseline or calibration_source not in CALIBRATION_SOURCES):
        raise ValueError("Use perception or synthetic as the source when editing a baseline")
    if baseline:
        source = calibration.source if calibration_source is None else calibration_source
        if source not in CALIBRATION_SOURCES and any(value is not None for value in baseline.values()):
            raise ValueError("Specify the calibration source for a measured or synthetic baseline")
        if source != calibration.source and any(
            value is not None for key, value in asdict(calibration).items()
            if key not in (*baseline, "source", "version")
        ):
            raise ValueError("Changing source would relabel other saved baselines; clear them first")
        calibration = replace(calibration, **baseline, source=source, version=None)
    return replace(profile, calibration=calibration, **updates)
