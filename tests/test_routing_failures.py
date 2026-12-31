"""Routing acknowledgement, failure-reason, and fail-closed transaction tests.

Covers: echoed acknowledgement matching (stale-ack safety), firmware error
reasons surfaced to the website, zero-load weight rejection, and the rule that
failed routing never creates a database record or reward.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pytest

from ml.decision import BoundingBox, Detection, RecyclingDecision
from plasticsense.hardware.base import BaseESP32Interface
from plasticsense.hardware.esp32_interface import ESP32SerialController
from plasticsense.hardware.weight_provider import SerialTelemetryWeightProvider
from plasticsense.services.pipeline import IntakePipelineService
from plasticsense.storage.db import StorageManager
from tests.test_esp32_serial import FakeSerial, ROUTE_CMD


def _valid_hdpe_decision() -> RecyclingDecision:
    detection = Detection(
        class_id=1,
        class_name="HDPE",
        confidence=0.636,
        bbox=BoundingBox(1, 1, 10, 10),
        is_primary=True,
    )
    return RecyclingDecision(
        status="VALID",
        is_valid=True,
        primary_material="HDPE",
        primary_confidence=0.636,
        primary_detection=detection,
        detections=[detection],
        confidence_threshold=0.60,
        fps=30.0,
        inference_time_ms=10.0,
        frame_id=1,
    )


class _CameraStub:
    def __init__(self) -> None:
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        self._frame = frame
        self._decision = _valid_hdpe_decision()

    def get_current_frame_and_decision(self, requested_frame_id=None):
        return self._frame, self._frame, self._decision


class _FreshWeightStub:
    """Serial-provider controller stub yielding a fresh real reading."""

    def __init__(self, grams: float = 42.5) -> None:
        import time as _time

        self._latest = {
            "weight_grams": grams,
            "timestamp": _time.time(),
            "age_s": 0.1,
            "fresh": True,
            "seq": 1,
            "rejected_count": 0,
        }

    def is_connected(self) -> bool:
        return True

    def get_latest_weight(self):
        return self._latest


class _ReasonedESP32(BaseESP32Interface):
    """Offline ESP32 that reports a specific firmware failure reason."""

    def __init__(self, reason: Optional[str]) -> None:
        self.last_route_failure = reason

    def is_connected(self) -> bool:
        return True

    def send_route_command(self, polymer_code: str, category: str, bin_id: str) -> bool:
        return False

    def get_status(self) -> Dict[str, Any]:
        return {"connected": True, "mode": "Serial", "port": "/dev/ttyUSB0"}


def _pipeline(tmp_path: Path, esp: BaseESP32Interface, grams: float = 42.5):
    storage = StorageManager(tmp_path / "db.sqlite", auto_seed_demo=False)
    pipeline = IntakePipelineService(
        camera_service=_CameraStub(),
        storage_manager=storage,
        weight_provider=SerialTelemetryWeightProvider(_FreshWeightStub(grams)),
        esp32_controller=esp,
    )
    return pipeline, storage


# ---------------------------------------------------------------------------
# Route failure reasons reach the website; nothing is persisted
# ---------------------------------------------------------------------------
def test_servo_power_lock_reason_is_surfaced_with_guidance(tmp_path: Path):
    esp = _ReasonedESP32("ERROR:SERVO_POWER_NOT_READY")
    pipeline, storage = _pipeline(tmp_path, esp)

    with pytest.raises(RuntimeError) as excinfo:
        pipeline.process_current_item()

    message = str(excinfo.value)
    assert "SERVO_POWER_NOT_READY" in message          # raw firmware reason
    assert "ROUTE_COMPLETE" in message                 # what was missing
    assert "SERVO_POWER_READY=true" in message         # operator guidance
    assert storage.count_records() == 0                # never saved as completed
    assert storage.get_recent_history() == []


def test_generic_route_failure_still_reports_no_ack(tmp_path: Path):
    esp = _ReasonedESP32("ERROR:UNKNOWN_ROUTE_CATEGORY")
    pipeline, storage = _pipeline(tmp_path, esp)

    with pytest.raises(RuntimeError, match="UNKNOWN_ROUTE_CATEGORY"):
        pipeline.process_current_item()

    assert storage.count_records() == 0


def test_route_failure_without_reason_falls_back_to_no_acknowledgement(tmp_path: Path):
    class _NoReason(_ReasonedESP32):
        def __init__(self) -> None:
            super().__init__(None)

    pipeline, storage = _pipeline(tmp_path, _NoReason())
    with pytest.raises(RuntimeError, match="no acknowledgement received"):
        pipeline.process_current_item()
    assert storage.count_records() == 0


# ---------------------------------------------------------------------------
# Zero-load weight is not a valid item weight
# ---------------------------------------------------------------------------
def test_zero_load_weight_fails_intake_without_actuation(tmp_path: Path):
    """A real scale reading ~0 g means no item on the platform: fail closed."""
    esp = _ReasonedESP32(None)  # would report failure if ever reached
    esp_ok_calls = []

    class _WouldRoute(_ReasonedESP32):
        def send_route_command(self, polymer_code, category, bin_id) -> bool:
            esp_ok_calls.append((polymer_code, category, bin_id))
            return True

    pipeline, storage = _pipeline(tmp_path, _WouldRoute(None), grams=0.0)

    result = pipeline.process_current_item()

    assert result.success is False
    assert result.error == "weight_no_load"
    assert "Place the item on the scale" in result.status_message
    assert result.steps[1]["status"] == "FAILED"
    assert storage.count_records() == 0
    assert esp_ok_calls == []  # servo command was NEVER attempted


def test_small_positive_weight_within_zero_band_fails_as_no_load(tmp_path: Path):
    pipeline, storage = _pipeline(tmp_path, _ReasonedESP32(None), grams=0.7)
    result = pipeline.process_current_item()
    assert result.success is False
    assert result.error == "weight_no_load"
    assert storage.count_records() == 0


def test_real_item_weight_proceeds_past_zero_check(tmp_path: Path):
    class _RouteOk(_ReasonedESP32):
        def __init__(self) -> None:
            super().__init__(None)
            self.calls = 0

        def send_route_command(self, polymer_code, category, bin_id) -> bool:
            self.calls += 1
            return True

    esp = _RouteOk()
    pipeline, storage = _pipeline(tmp_path, esp, grams=42.5)
    result = pipeline.process_current_item()

    assert result.success is True
    assert esp.calls == 1
    assert storage.count_records() == 1


# ---------------------------------------------------------------------------
# Acknowledgement matching (stale-ack safety)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "ack,polymer,bin_id,expected",
    [
        ("ROUTE_COMPLETE", "PET", "2", True),          # legacy firmware
        ("ROUTE_COMPLETE:PET:2", "PET", "2", True),
        ("ROUTE_COMPLETE:PET:2", "HDPE", "2", False),  # stale
        ("ROUTE_COMPLETE:PET:2", "PET", "1", False),
        ("ERROR:SERVO_POWER_NOT_READY", "PET", "2", False),
        ("TARE_COMPLETE", "PET", "2", False),
        (None, "PET", "2", False),
    ],
)
def test_route_ack_matching(ack, polymer, bin_id, expected):
    assert (
        ESP32SerialController._route_ack_matches(ack, polymer, bin_id) is expected
    )


def _controller(script, route_timeout: float = 1.0) -> ESP32SerialController:
    esp = ESP32SerialController(port=None, route_timeout=route_timeout)
    esp.serial_connection = FakeSerial(script)
    esp._connected = True
    return esp


def test_route_accepts_matching_echo_ack():
    esp = _controller({ROUTE_CMD: ["ROUTE_COMPLETE:PVC:1"]})
    assert esp.send_route_command("PVC", "Chemical", "1") is True
    assert esp.last_route_failure is None


def test_route_rejects_stale_echo_ack_and_records_reason():
    esp = _controller({ROUTE_CMD: ["ROUTE_COMPLETE:HDPE:2"]})
    assert esp.send_route_command("PVC", "Chemical", "1") is False
    assert esp.last_route_failure is not None
    assert "stale/mismatched" in esp.last_route_failure


def test_route_failure_reason_captures_firmware_error():
    esp = _controller({ROUTE_CMD: ["ERROR:SERVO_POWER_NOT_READY"]})
    assert esp.send_route_command("PVC", "Chemical", "1") is False
    assert esp.last_route_failure == "ERROR:SERVO_POWER_NOT_READY"


def test_route_timeout_records_reason_and_no_success():
    esp = _controller({ROUTE_CMD: []}, route_timeout=0.3)
    assert esp.send_route_command("PVC", "Chemical", "1") is False
    assert "timeout" in esp.last_route_failure
