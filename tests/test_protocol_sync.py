"""Protocol-sync and calibration command tests for the ESP32 serial link.

Keeps the Python side aligned with ~/PlasticSense-ESP32/src/main.cpp:
calibration commands, hardware-status line prefixes that must NEVER be
consumed as command acknowledgements, and the safety gates themselves.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from plasticsense.hardware.esp32_interface import ESP32SerialController
from tests.test_esp32_serial import FakeSerial

FIRMWARE_MAIN = Path.home() / "PlasticSense-ESP32" / "src" / "main.cpp"

pytestmark = pytest.mark.skipif(
    not FIRMWARE_MAIN.exists(),
    reason="ESP32 firmware source not present on this machine",
)


# ---------------------------------------------------------------------------
# Firmware source invariants (protocol + safety)
# ---------------------------------------------------------------------------
def test_firmware_declares_servo_safety_gate():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert "constexpr bool SERVO_POWER_READY" in source
    # Routing must consult the gate before actuating.
    assert "!servoAttached || !SERVO_POWER_READY" in source


def test_firmware_route_ack_echoes_request():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert 'Serial.printf("ROUTE_COMPLETE:%s:%s\\n"' in source


def test_firmware_emits_tare_and_calibration_completes():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert '"TARE_COMPLETE"' in source
    assert '"CAL_COMPLETE:%.4f\\n"' in source
    assert '"CAL?") == 0' in source


def test_firmware_status_lines_do_not_use_error_prefix():
    """HX711:NOT_READY / WEIGHT_ERROR: are telemetry health, not command
    acks — they must not use the ERROR: prefix or a pending command could
    consume them as a failure response."""
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert '"HX711:NOT_READY"' in source
    assert '"WEIGHT_ERROR:OUT_OF_RANGE"' in source
    assert '"ERROR:HX711_NOT_READY"' in source  # still used for TARE rejection


def test_firmware_tare_has_stability_and_zero_verification():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert "captureStableBaseline" in source
    assert "ERROR:TARE_UNSTABLE" in source
    assert "ERROR:TARE_FAILED" in source


def test_firmware_tare_uses_bounded_hx711_readiness_waits():
    """The TARE gate and zero verification must WAIT for the ADC instead of
    sampling DOUT once (which fails right after a blocking weight read), and
    must never use the unbounded wait_ready() that could hang forever."""
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")

    tare_block = source[source.index('if (strcmp(command, "TARE") == 0) {'):]
    tare_block = tare_block[: tare_block.index("// CAL?")]
    assert "scale.is_ready()" not in tare_block
    assert tare_block.count("scale.wait_ready_timeout(2000)") == 2

    verify_block = source[source.index("bool verifyPostTareZero"):]
    verify_block = verify_block[: verify_block.index("\n}")]
    assert "scale.is_ready()" not in verify_block
    assert "scale.wait_ready_timeout(2000)" in verify_block

    # Bounded only: no call without a timeout.
    assert "scale.wait_ready()" not in source
    assert "wait_ready_timeout(0)" not in source

    # Existing safeguards stay intact.
    assert "scale.tare(20)" in source
    assert "TARE_STABLE_TIMEOUT_MS" in source
    assert "TARE_ZERO_VERIFY_G" in source
    assert "persistTareOffset();" in source


def test_firmware_validates_polymer_and_bin():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    for token in (
        "ERROR:UNKNOWN_POLYMER",
        "ERROR:INVALID_BIN_ID",
        "ERROR:BIN_POLYMER_MISMATCH",
        "ERROR:UNKNOWN_ROUTE_CATEGORY",
        "ERROR:INVALID_ROUTE_FORMAT",
    ):
        assert token in source, f"missing firmware rejection: {token}"


# ---------------------------------------------------------------------------
# Python: hardware-status lines are never acks; calibration round-trips
# ---------------------------------------------------------------------------
def test_hx711_status_line_never_satisfies_pending_ack():
    esp = ESP32SerialController(port=None)
    esp._prepare_ack_slot()

    esp._handle_line("HX711:NOT_READY")
    esp._handle_line("WEIGHT_ERROR:OUT_OF_RANGE")

    assert not esp._ack_event.is_set()
    assert esp._ack_line is None
    # The rejected sample is still counted for diagnostics.
    assert esp._weight_rejected == 1


def test_error_line_still_satisfies_pending_command_ack():
    esp = ESP32SerialController(port=None)
    esp._prepare_ack_slot()
    esp._handle_line("ERROR:SERVO_POWER_NOT_READY")
    assert esp._ack_event.is_set()
    assert esp._ack_line == "ERROR:SERVO_POWER_NOT_READY"


def _controller(script) -> ESP32SerialController:
    esp = ESP32SerialController(port=None)
    esp.serial_connection = FakeSerial(script)
    esp._connected = True
    return esp


def test_send_calibration_acknowledged_and_persisted_by_firmware():
    esp = _controller({"CAL:-421.5600": ["CAL_COMPLETE:-421.5600"]})

    assert esp.send_calibration(-421.56) is True
    assert esp.serial_connection.writes == [b"CAL:-421.5600\n"]


def test_send_calibration_rejects_invalid_factors_without_writing():
    esp = _controller({})

    assert esp.send_calibration(0.0) is False
    assert esp.send_calibration(math.nan) is False
    assert esp.send_calibration(math.inf) is False
    assert esp.serial_connection.writes == []  # never transmitted


def test_send_calibration_legacy_firmware_fails_clearly():
    esp = _controller({"CAL:-100.0000": ["ERROR:UNKNOWN_COMMAND"]})
    assert esp.send_calibration(-100.0) is False


def test_send_calibration_not_connected_fails():
    esp = ESP32SerialController(port=None)
    assert esp.send_calibration(-421.56) is False


def test_query_calibration_returns_factor():
    esp = _controller({"CAL?": ["CAL:-421.5600"]})
    assert esp.query_calibration() == pytest.approx(-421.56)


def test_query_calibration_returns_none_on_error_or_timeout():
    legacy = _controller({"CAL?": ["ERROR:UNKNOWN_COMMAND"]})
    assert legacy.query_calibration() is None

    silent = _controller({"CAL?": []})
    assert silent.query_calibration(timeout=0.3) is None
