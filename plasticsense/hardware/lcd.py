"""Validated LCD flow protocol shared with the ESP32 firmware.

The display text lives in the firmware
(``~/PlasticSense-ESP32/src/main.cpp``); the host only selects a state and,
for a completed transaction, the three numeric values. No free-form text can
be sent to the display, so an arbitrary string can never be pushed to the LCD.

Protocol (one command per line, ``\\n`` terminated):

    LCD:IDLE
    LCD:PROCESSING
    LCD:RESULT:<weight_g>:<reward_rs>:<points>
    LCD:ERROR:<code>            code in LCD_ERROR_CODES

Acknowledgements emitted by the firmware:

    LCD_OK:<STATE>[:<echoed values>]
    LCD_ERROR:<REASON>
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

LCD_STATE_IDLE = "IDLE"
LCD_STATE_PROCESSING = "PROCESSING"
LCD_STATE_RESULT = "RESULT"
LCD_STATE_ERROR = "ERROR"

LCD_STATES: Tuple[str, ...] = (
    LCD_STATE_IDLE,
    LCD_STATE_PROCESSING,
    LCD_STATE_RESULT,
    LCD_STATE_ERROR,
)

# Only these failure reasons may be displayed. The firmware maps each code to
# a concise, fixed message; the host can never inject text.
LCD_ERROR_DETECTION = "DETECTION"
LCD_ERROR_WEIGHT = "WEIGHT"
LCD_ERROR_ROUTE = "ROUTE"
LCD_ERROR_SAVE = "SAVE"
LCD_ERROR_BUSY = "BUSY"
LCD_ERROR_TIMEOUT = "TIMEOUT"
LCD_ERROR_UNKNOWN = "UNKNOWN"

LCD_ERROR_CODES: Tuple[str, ...] = (
    LCD_ERROR_DETECTION,
    LCD_ERROR_WEIGHT,
    LCD_ERROR_ROUTE,
    LCD_ERROR_SAVE,
    LCD_ERROR_BUSY,
    LCD_ERROR_TIMEOUT,
    LCD_ERROR_UNKNOWN,
)

# Bounds mirrored by the firmware validation.
MAX_WEIGHT_G = 5000.0
MAX_REWARD_RS = 100000.0
MAX_POINTS = 1000000


def _as_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def build_lcd_command(
    state: str,
    *,
    weight_grams: Optional[float] = None,
    reward_rs: Optional[float] = None,
    points: Optional[float] = None,
    error_code: Optional[str] = None,
) -> str:
    """Builds one validated LCD command for the firmware.

    Raises ValueError for an unknown state, unexpected values, or values out
    of the ranges the firmware accepts — the caller must never put an invalid
    command on the serial link.
    """
    if state not in LCD_STATES:
        raise ValueError(f"unknown LCD state {state!r}")

    if state == LCD_STATE_IDLE or state == LCD_STATE_PROCESSING:
        if (
            weight_grams is not None
            or reward_rs is not None
            or points is not None
            or error_code is not None
        ):
            raise ValueError(f"{state} does not take values")
        return f"LCD:{state}"

    if state == LCD_STATE_ERROR:
        if (
            weight_grams is not None
            or reward_rs is not None
            or points is not None
        ):
            raise ValueError("ERROR does not take transaction values")
        if error_code not in LCD_ERROR_CODES:
            raise ValueError(f"unknown LCD error code {error_code!r}")
        return f"LCD:ERROR:{error_code}"

    # RESULT: the actual values of the recorded transaction.
    if error_code is not None:
        raise ValueError("RESULT does not take an error code")
    if weight_grams is None or reward_rs is None or points is None:
        raise ValueError("RESULT requires weight_grams, reward_rs and points")

    weight = _as_finite(weight_grams, "weight_grams")
    reward = _as_finite(reward_rs, "reward_rs")
    points_value = _as_finite(points, "points")

    if weight < 0.0 or weight > MAX_WEIGHT_G:
        raise ValueError(f"weight_grams out of range: {weight!r}")
    if reward < 0.0 or reward > MAX_REWARD_RS:
        raise ValueError(f"reward_rs out of range: {reward!r}")
    if points_value < 0.0 or points_value > MAX_POINTS:
        raise ValueError(f"points out of range: {points_value!r}")

    return f"LCD:RESULT:{weight:.1f}:{reward:.2f}:{int(round(points_value))}"


def parse_lcd_ack(line: str) -> Optional[Tuple[bool, str]]:
    """Parses an LCD acknowledgement line.

    Returns ``(True, state)`` for ``LCD_OK:<state>[:...]``,
    ``(False, reason)`` for ``LCD_ERROR:<reason>`` and None when the line is
    not an LCD acknowledgement at all.
    """
    if not line:
        return None

    if line.startswith("LCD_OK:"):
        state = line[len("LCD_OK:"):].split(":", 1)[0].strip().upper()
        if state not in LCD_STATES:
            return (False, f"unexpected state {state!r}")
        return (True, state)

    if line.startswith("LCD_ERROR:"):
        reason = line[len("LCD_ERROR:"):].strip() or "unknown"
        return (False, reason)

    return None
