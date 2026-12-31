"""Weight telemetry, freshness, validation, and anti-fabrication tests.

Covers: valid telemetry, missing telemetry, stale readings, malformed values,
NaN/infinity, disconnected ESP32/HX711, mock-vs-real isolation, and the rule
that no transaction is recorded without a trustworthy weight.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from ml.decision import BoundingBox, Detection, RecyclingDecision
from plasticsense.hardware.base import BaseWeightProvider, WeightUnavailableError
from plasticsense.hardware.esp32_interface import (
    ESP32SerialController,
    MockESP32Controller,
    parse_weight_telemetry,
)
from plasticsense.hardware.weight_provider import (
    MockWeightProvider,
    SerialTelemetryWeightProvider,
)
from plasticsense.services.pipeline import IntakePipelineService
from plasticsense.storage.db import StorageManager


# ---------------------------------------------------------------------------
# Telemetry line parsing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "line,expected_status,expected_value",
    [
        ("WEIGHT:12.4 g", "ok", 12.4),
        ("WEIGHT:12.4", "ok", 12.4),
        ("WEIGHT:0.0 g", "ok", 0.0),
        ("WEIGHT:-0.3 g", "ok", -0.3),          # tare-noise band, still finite
        ("WEIGHT:5000 g", "ok", 5000.0),         # plausibility boundary
        ("WEIGHT:abc g", "malformed", None),
        ("WEIGHT:12.4 xyz", "malformed", None),
        ("WEIGHT:", "malformed", None),
        ("NOPE:12.4 g", "malformed", None),
        ("WEIGHT:nan g", "non_finite", None),
        ("WEIGHT:inf g", "non_finite", None),
        ("WEIGHT:-inf g", "non_finite", None),
        ("WEIGHT:99999 g", "implausible", 99999.0),
        ("WEIGHT:-50 g", "implausible", -50.0),
    ],
)
def test_parse_weight_telemetry(line, expected_status, expected_value):
    status, value = parse_weight_telemetry(line)
    assert status == expected_status
    if expected_value is None:
        assert value is None
    else:
        assert value == pytest.approx(expected_value)


# ---------------------------------------------------------------------------
# Controller telemetry state and freshness
# ---------------------------------------------------------------------------
def test_controller_stores_fresh_weight_telemetry():
    esp = ESP32SerialController(port=None)
    assert esp.get_latest_weight() is None  # nothing invented before data arrives

    esp._handle_line("WEIGHT:12.4 g")

    latest = esp.get_latest_weight()
    assert latest is not None
    assert latest["weight_grams"] == pytest.approx(12.4)
    assert latest["fresh"] is True
    assert latest["age_s"] < 1.0
    assert latest["seq"] == 1
    assert latest["timestamp"] == pytest.approx(time.time(), abs=5.0)


def test_controller_weight_becomes_stale():
    esp = ESP32SerialController(port=None, weight_stale_after_s=0.05)
    esp._handle_line("WEIGHT:12.4 g")
    time.sleep(0.12)
    latest = esp.get_latest_weight()
    assert latest is not None
    assert latest["fresh"] is False


def test_controller_rejects_invalid_telemetry_without_storing():
    esp = ESP32SerialController(port=None)
    esp._handle_line("WEIGHT:10.0 g")

    for line in ("WEIGHT:nan g", "WEIGHT:inf g", "WEIGHT:abc g", "WEIGHT:99999 g"):
        esp._handle_line(line)

    latest = esp.get_latest_weight()
    assert latest["weight_grams"] == pytest.approx(10.0)  # untouched by garbage
    assert latest["seq"] == 1
    assert esp._weight_rejected == 4


# ---------------------------------------------------------------------------
# SerialTelemetryWeightProvider: real readings, fail-closed behavior
# ---------------------------------------------------------------------------
class _StubController:
    """Minimal serial-controller stand-in exposing telemetry state."""

    def __init__(self, latest: Optional[dict] = None, connected: bool = True) -> None:
        self._latest = latest
        self._connected = connected

    def is_connected(self) -> bool:
        return self._connected

    def get_latest_weight(self) -> Optional[dict]:
        return self._latest


def _fresh_latest(grams: float = 12.4, age_s: float = 0.2) -> dict:
    return {
        "weight_grams": grams,
        "timestamp": time.time() - age_s,
        "age_s": age_s,
        "fresh": True,
        "seq": 1,
        "rejected_count": 0,
    }


def test_serial_provider_returns_real_fresh_reading():
    provider = SerialTelemetryWeightProvider(
        _StubController(latest=_fresh_latest(42.5, age_s=0.3))
    )

    reading = provider.get_weight("PET")  # polymer argument must be ignored

    assert reading.weight_grams == pytest.approx(42.5)
    assert reading.weight_kg == pytest.approx(0.0425)
    assert reading.is_mock is False
    assert reading.sensor_connected is True
    assert reading.unit == "g"
    assert reading.timestamp == pytest.approx(time.time(), abs=5.0)


def test_serial_provider_missing_telemetry_raises():
    provider = SerialTelemetryWeightProvider(_StubController(latest=None))
    with pytest.raises(WeightUnavailableError, match="No weight telemetry"):
        provider.get_weight("HDPE")
    assert provider.is_connected() is False


def test_serial_provider_stale_telemetry_raises():
    stale = {"weight_grams": 12.4, "timestamp": time.time() - 30.0,
             "age_s": 30.0, "fresh": False, "seq": 1, "rejected_count": 0}
    provider = SerialTelemetryWeightProvider(_StubController(latest=stale))
    with pytest.raises(WeightUnavailableError, match="stale"):
        provider.get_weight()


def test_serial_provider_disconnected_raises():
    provider = SerialTelemetryWeightProvider(
        _StubController(latest=_fresh_latest(), connected=False)
    )
    with pytest.raises(WeightUnavailableError, match="serial connection unavailable"):
        provider.get_weight()
    assert provider.is_connected() is False


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_serial_provider_non_finite_raises(bad_value):
    provider = SerialTelemetryWeightProvider(
        _StubController(latest=_fresh_latest(bad_value))
    )
    with pytest.raises(WeightUnavailableError, match="finite"):
        provider.get_weight()


def test_serial_provider_negative_beyond_tolerance_requires_tare():
    # -3.0 g: outside the +/-1 g zero band but within the plausible range ->
    # the platform is untared; the message must say TARE (not hide the sign).
    provider = SerialTelemetryWeightProvider(_StubController(latest=_fresh_latest(-3.0)))
    with pytest.raises(WeightUnavailableError, match="needs taring"):
        provider.get_weight()


def test_serial_provider_near_zero_noise_is_normalized_to_zero():
    # Documented +/-1 g zero band: small negative noise on an empty tared
    # platform reads as 0.0 g — it is NOT rejected and NOT abs()-flipped
    # from a significantly negative value.
    provider = SerialTelemetryWeightProvider(_StubController(latest=_fresh_latest(-0.4)))
    reading = provider.get_weight()
    assert reading.weight_grams == 0.0
    assert reading.is_mock is False


def test_serial_provider_far_negative_reports_calibration_problem():
    # < WEIGHT_MIN_G (-5 g): far below zero -> reversed factor / wiring.
    provider = SerialTelemetryWeightProvider(_StubController(latest=_fresh_latest(-24.45)))
    with pytest.raises(WeightUnavailableError, match="far below zero"):
        provider.get_weight()


def test_serial_provider_implausible_and_negative_raise():
    too_big = SerialTelemetryWeightProvider(
        _StubController(latest=_fresh_latest(99999.0))
    )
    with pytest.raises(WeightUnavailableError, match="plausible maximum"):
        too_big.get_weight()


def test_serial_provider_snapshot_states():
    real = SerialTelemetryWeightProvider(
        _StubController(latest=_fresh_latest(12.4, age_s=0.25))
    )
    snap = real.snapshot()
    assert snap["available"] is True
    assert snap["weight_grams"] == pytest.approx(12.4)
    assert snap["age_s"] == pytest.approx(0.25, abs=0.05)
    assert snap["is_mock"] is False
    assert snap["unit"] == "g"
    assert "12.4 g" in snap["status_text"]

    down = SerialTelemetryWeightProvider(_StubController(latest=None))
    snap = down.snapshot()
    assert snap["available"] is False
    assert snap["weight_grams"] is None
    assert snap["is_mock"] is False
    assert snap["status_text"]


def test_mock_vs_real_provider_identification():
    mock = MockWeightProvider(seed=3)
    mock_snap = mock.snapshot()
    assert mock_snap["is_mock"] is True
    assert "Demo" in mock_snap["status_text"]
    assert mock.get_status()["is_mock"] is True
    assert mock.get_status()["connected"] is False

    real = SerialTelemetryWeightProvider(_StubController(latest=_fresh_latest()))
    real_snap = real.snapshot()
    assert real_snap["is_mock"] is False
    assert real.get_status()["is_mock"] is False
    # The two providers must never be confusable.
    assert real_snap["is_mock"] != mock_snap["is_mock"]


def test_serial_provider_without_telemetry_source_raises():
    # MockESP32Controller has no get_latest_weight: serial-weight mode bound to
    # it must fail closed, not fabricate.
    provider = SerialTelemetryWeightProvider(MockESP32Controller())
    with pytest.raises(WeightUnavailableError, match="telemetry source unavailable"):
        provider.get_weight()
    assert provider.snapshot()["available"] is False


# ---------------------------------------------------------------------------
# Pipeline: no trustworthy weight => no actuation, no record
# ---------------------------------------------------------------------------
def _valid_hdpe_decision(frame_id: int = 0) -> RecyclingDecision:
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
        frame_id=frame_id,
    )


class _CameraStub:
    def __init__(self, frame: np.ndarray, decision: RecyclingDecision) -> None:
        self._frame = frame
        self._decision = decision

    def get_current_frame_and_decision(self, requested_frame_id=None):
        return self._frame, self._frame, self._decision


def _pipeline(tmp_path: Path, weight_provider: BaseWeightProvider, esp=None):
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp = esp or MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=_CameraStub(frame, _valid_hdpe_decision()),
        storage_manager=storage,
        weight_provider=weight_provider,
        esp32_controller=esp,
    )
    return pipeline, storage, esp


def test_pipeline_rejects_intake_when_weight_unavailable(tmp_path: Path):
    """No fresh HX711 telemetry => NO actuation, NO database record."""
    provider = SerialTelemetryWeightProvider(_StubController(latest=None))
    pipeline, storage, esp = _pipeline(tmp_path, provider)

    result = pipeline.process_current_item()

    assert result.success is False
    assert result.error == "weight_unavailable"
    assert result.weight_grams is None
    assert result.weight_kg is None
    assert result.weight_formatted == "Sensor unavailable"
    assert "Weight measurement unavailable" in result.status_message
    assert result.steps[0]["status"] == "DONE"    # detection succeeded
    assert result.steps[1]["status"] == "FAILED"  # weight rejected
    assert storage.count_records() == 0          # nothing persisted
    assert esp.command_log == []                 # servo NEVER commanded


def test_pipeline_rejects_intake_when_weight_stale(tmp_path: Path):
    stale = {"weight_grams": 20.0, "timestamp": time.time() - 60.0,
             "age_s": 60.0, "fresh": False, "seq": 1, "rejected_count": 0}
    provider = SerialTelemetryWeightProvider(_StubController(latest=stale))
    pipeline, storage, esp = _pipeline(tmp_path, provider)

    result = pipeline.process_current_item()

    assert result.success is False
    assert "stale" in result.status_message
    assert storage.count_records() == 0
    assert esp.command_log == []


def test_pipeline_saves_real_weight_and_flags_it_real(tmp_path: Path):
    provider = SerialTelemetryWeightProvider(
        _StubController(latest=_fresh_latest(42.5, age_s=0.2))
    )
    pipeline, storage, _ = _pipeline(tmp_path, provider)

    result = pipeline.process_current_item()

    assert result.success is True
    assert result.weight_grams == pytest.approx(42.5)
    assert result.is_mock_weight is False
    history = storage.get_recent_history()
    assert history[0]["weight_grams"] == pytest.approx(42.5)
    assert history[0]["is_demo"] is False  # recorded as a real measurement


def test_pipeline_mock_weight_is_persisted_as_demo(tmp_path: Path):
    """Mock weights may only be persisted explicitly marked as demo."""
    provider = MockWeightProvider(seed=11)
    pipeline, storage, _ = _pipeline(tmp_path, provider)

    result = pipeline.process_current_item()

    assert result.success is True
    assert result.is_mock_weight is True
    assert "Demo Weight" in result.steps[1]["message"]
    history = storage.get_recent_history()
    assert history[0]["is_demo"] is True   # never masquerades as real


def test_default_weight_provider_still_fails_closed_without_serial(tmp_path: Path):
    """Pipeline defaulting to Mock is explicit; a serial provider with a dead
    ESP32 (no telemetry ever) must block the transaction."""
    dead_serial = SerialTelemetryWeightProvider(
        _StubController(latest=None, connected=True)
    )
    pipeline, storage, esp = _pipeline(tmp_path, dead_serial)

    result = pipeline.process_current_item()

    assert result.success is False
    assert storage.count_records() == 0
    assert esp.command_log == []
