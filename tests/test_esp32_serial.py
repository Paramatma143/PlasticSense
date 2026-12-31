"""Protocol-level tests for the ESP32 serial controller.

Uses a scripted fake serial endpoint mirroring the firmware in
~/PlasticSense-ESP32/src/main.cpp. No real serial port is opened and no servo
is moved.
"""

from __future__ import annotations

import time
from typing import Dict, List

import pytest

from plasticsense.hardware.esp32_interface import (
    ESP32SerialController,
    MockESP32Controller,
    normalize_bin_id,
)

ROUTE_CMD = "ROUTE:PVC:1:Chemical"


class FakeSerial:
    """Scripted stand-in for pyserial.Serial driven by written commands."""

    def __init__(self, script: Dict[str, List[str]]) -> None:
        self.is_open = True
        self.script = script
        self.writes: List[bytes] = []
        self._pending: List[bytes] = []
        self.reset_count = 0

    def reset_input_buffer(self) -> None:
        self.reset_count += 1
        self._pending.clear()

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        command = data.decode("utf-8").strip()
        self._pending.extend(
            (line + "\n").encode("utf-8") for line in self.script.get(command, [])
        )
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        if self._pending:
            return self._pending.pop(0)
        time.sleep(0.005)
        return b""


def _controller(script: Dict[str, List[str]], route_timeout: float = 1.0) -> ESP32SerialController:
    esp = ESP32SerialController(port=None, route_timeout=route_timeout)
    esp.serial_connection = FakeSerial(script)
    esp._connected = True
    return esp


def test_serial_route_acknowledged_with_route_complete():
    """Firmware noise (WEIGHT, ROUTE_ACCEPTED, SERVO_POSITION) is skipped and
    ROUTE_COMPLETE confirms the actuation."""
    esp = _controller({
        ROUTE_CMD: [
            "ROUTE_ACCEPTED:PVC:1:Chemical",
            "WEIGHT:54.2 g",
            "SERVO_POSITION:180",
            "WEIGHT:54.1 g",
            "SERVO_POSITION:0",
            "ROUTE_COMPLETE",
        ],
    })

    ok = esp.send_route_command("PVC", "Chemical", "1")

    assert ok is True
    assert esp.serial_connection.writes == [b"ROUTE:PVC:1:Chemical\n"]


def test_serial_route_error_response_fails_fast():
    """The firmware's 'ERROR: ...' failure lines are treated as route failure
    (not waited out until timeout)."""
    esp = _controller({
        ROUTE_CMD: ["ERROR: Unknown polymer"],
    })

    start = time.monotonic()
    ok = esp.send_route_command("PVC", "Chemical", "1")

    assert ok is False
    assert time.monotonic() - start < 0.9


def test_serial_route_error_prefix_fails():
    esp = _controller({
        ROUTE_CMD: ["ROUTE_ERROR: servo jammed"],
    })

    assert esp.send_route_command("PVC", "Chemical", "1") is False


def test_serial_route_timeout_returns_false():
    """No acknowledgement within the deadline is a failure, never a success."""
    esp = _controller({ROUTE_CMD: []}, route_timeout=0.3)

    start = time.monotonic()
    ok = esp.send_route_command("PVC", "Chemical", "1")
    elapsed = time.monotonic() - start

    assert ok is False
    assert 0.2 <= elapsed < 2.0


def test_serial_not_connected_never_reports_success():
    esp = ESP32SerialController(port="/dev/nonexistent_uart")

    assert esp.is_connected() is False
    assert esp.send_route_command("PVC", "Chemical", "1") is False
    assert esp.serial_connection is None


def test_serial_explicit_port_never_falls_back_to_other_devices(tmp_path, monkeypatch):
    """An explicitly configured port is authoritative: if it cannot be opened,
    the controller must not silently attach to a different serial device."""
    fake_port = tmp_path / "fake_uart"
    fake_port.write_text("")
    opened = []

    class _BoomSerial:
        def __init__(self, *args, **kwargs):
            opened.append(args[0])
            raise OSError("device busy")

    import serial as _serial_mod
    monkeypatch.setattr(_serial_mod, "Serial", _BoomSerial)

    esp = ESP32SerialController(port=str(fake_port))
    connected = esp.connect()

    assert connected is False
    assert esp.is_connected() is False
    assert opened == [str(fake_port)]  # never probed other ports


def test_mock_controller_is_clearly_labelled_as_simulated():
    """The mock must never be mistaken for physical actuation."""
    mock = MockESP32Controller()

    assert mock.is_connected() is False
    assert mock.send_route_command("PVC", "Chemical", "1") is True

    status = mock.get_status()
    assert status["connected"] is False
    assert "Mock" in status["status_text"]
    assert "Mock" in status["mode"]
    assert "NOT" in status["details"]  # "servo was NOT physically actuated"
    assert mock.command_log[-1]["command_string"] == ROUTE_CMD


# ---------------------------------------------------------------------------
# Bin id contract: the firmware accepts exactly "1", "2" and "3"
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "polymer, category, bin_id",
    [
        ("PVC", "Chemical", "1"),        # bin 1 = chemical
        ("PET", "Mechanical", "2"),      # bin 2 = mechanical
        ("UNKNOWN", "Rejected", "3"),    # bin 3 = rejected / manual sort
    ],
)
def test_serial_route_accepts_each_physical_bin(polymer, category, bin_id):
    """All three physical bins are routable and confirmed by ROUTE_COMPLETE."""
    command = f"ROUTE:{polymer}:{bin_id}:{category}"
    esp = _controller({command: [f"ROUTE_COMPLETE:{polymer}:{bin_id}"]})

    ok = esp.send_route_command(polymer, category, bin_id)

    assert ok is True
    assert esp.serial_connection.writes == [f"{command}\n".encode("utf-8")]


@pytest.mark.parametrize(
    "bad_bin_id", ["0", "4", "9", "10", "", "  ", "BIN_9_ABS", "bin_1", None]
)
def test_serial_route_refuses_an_invalid_bin_id(bad_bin_id):
    """An unsupported bin id never reaches the wire: the firmware would
    answer ERROR:INVALID_BIN_ID and the item would be lost."""
    esp = _controller({ROUTE_CMD: ["ROUTE_COMPLETE:PVC:1"]})

    ok = esp.send_route_command("PVC", "Chemical", bad_bin_id)

    assert ok is False
    assert esp.serial_connection.writes == []
    assert "bin id" in (esp.last_route_failure or "")


def test_serial_route_normalizes_legacy_bin_ids():
    """A legacy id is translated to the physical bin number; the legacy id
    itself is never put on the wire."""
    esp = _controller({"ROUTE:HDPE:2:Mechanical": ["ROUTE_COMPLETE:HDPE:2"]})

    ok = esp.send_route_command("HDPE", "Mechanical", "BIN_2_HDPE")

    assert ok is True
    assert esp.serial_connection.writes == [b"ROUTE:HDPE:2:Mechanical\n"]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1", "1"), ("2", "2"), ("3", "3"),
        (1, "1"), (2, "2"), (3, "3"),
        (" 2 ", "2"),
        ("BIN_1_PET", "2"), ("BIN_2_HDPE", "2"), ("BIN_5_PP", "2"),
        ("BIN_3_PVC", "1"), ("BIN_4_LDPE", "1"), ("BIN_6_PS", "1"),
        ("BIN_REJECT", "3"),
        ("0", None), ("4", None), ("", None), (None, None), ("nonsense", None),
    ],
)
def test_normalize_bin_id(raw, expected):
    assert normalize_bin_id(raw) == expected


def test_mock_controller_refuses_an_invalid_bin_id():
    """The mock mirrors the firmware's acceptance rules, so a bad id is
    caught in tests instead of on the machine."""
    mock = MockESP32Controller()

    assert mock.send_route_command("PVC", "Chemical", "4") is False
    assert mock.command_log == []
    assert "bin id" in (mock.last_route_failure or "")


def test_serial_route_captures_weight_telemetry():
    """WEIGHT lines streamed during a route are captured as live telemetry."""
    esp = _controller({
        ROUTE_CMD: [
            "WEIGHT:54.2 g",
            "ROUTE_COMPLETE",
            "WEIGHT:54.1 g",
        ],
    })

    ok = esp.send_route_command("PVC", "Chemical", "1")

    assert ok is True
    latest = esp.get_latest_weight()
    assert latest is not None
    assert latest["weight_grams"] == pytest.approx(54.1)
    assert latest["fresh"] is True


def test_serial_tare_acknowledged():
    """TARE completes only on the firmware's explicit TARE_COMPLETE ack."""
    esp = _controller({"TARE": ["TARE_COMPLETE"]})

    ok = esp.send_tare()

    assert ok is True
    assert esp.serial_connection.writes == [b"TARE\n"]
    assert esp.last_tare_failure is None


def test_serial_tare_firmware_error_fails_and_is_preserved():
    esp = _controller({"TARE": ["ERROR: HX711 not ready"]})

    start = time.monotonic()
    ok = esp.send_tare()

    assert ok is False
    assert time.monotonic() - start < 1.0  # fails fast, not by timeout
    # The exact firmware reply survives for the API/UI.
    assert esp.last_tare_failure == "ERROR: HX711 not ready"


@pytest.mark.parametrize(
    "reply",
    [
        "ERROR:HX711_NOT_READY",
        "ERROR:TARE_UNSTABLE",
        "ERROR:TARE_FAILED:1.23",
    ],
)
def test_serial_tare_keeps_the_actual_hx711_error(reply):
    esp = _controller({"TARE": [reply]})

    assert esp.send_tare() is False
    assert esp.last_tare_failure == reply


def test_serial_tare_timeout_returns_false():
    esp = _controller({"TARE": []})

    ok = esp.send_tare(timeout=0.3)

    assert ok is False
    assert esp.last_tare_failure == "TIMEOUT"


def test_serial_tare_not_connected_returns_false():
    esp = ESP32SerialController(port=None)

    assert esp.send_tare() is False
    assert esp.last_tare_failure == "NOT_CONNECTED"
