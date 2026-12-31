"""IR intake-session tests: polarity, session lifecycle, confirmation-only
actuation, real-weight validation, route acknowledgement and lock cleanup.

The IR sensor mounted beside the LCD is ACTIVE LOW: the GPIO reads HIGH (1)
when the beam is clear and LOW (0) when an object is present. The firmware
(~/PlasticSense-ESP32/src/main.cpp) reports the raw level as ``IR_STATE:<n>``
followed by the semantic ``OBJECT_DETECTED`` / ``NO_OBJECT`` event.

Detection is NOT actuation: an IR trigger may only STAGE an item. The servo is
moved exclusively by the dashboard's confirmation action.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml.decision import BoundingBox, Detection, RecyclingDecision
from plasticsense.app import create_app
from plasticsense.hardware.base import BaseESP32Interface
from plasticsense.hardware.esp32_interface import (
    ESP32SerialController,
    MockESP32Controller,
)
from plasticsense.hardware.weight_provider import (
    MockWeightProvider,
    SerialTelemetryWeightProvider,
)
from plasticsense.services.ir_intake import (
    SESSION_STAGED,
    SESSION_STAGING,
    IrIntakeSessionWorker,
)
from plasticsense.services.pipeline import IntakePipelineService
from plasticsense.storage.db import StorageManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _valid_decision(material: str = "HDPE", frame_id: int = 5,
                    confidence: float = 0.636) -> RecyclingDecision:
    detection = Detection(
        class_id=1,
        class_name=material,
        confidence=confidence,
        bbox=BoundingBox(1, 1, 10, 10),
        is_primary=True,
    )
    return RecyclingDecision(
        status="VALID",
        is_valid=True,
        primary_material=material,
        primary_confidence=confidence,
        primary_detection=detection,
        detections=[detection],
        confidence_threshold=0.35,
        fps=30.0,
        inference_time_ms=10.0,
        frame_id=frame_id,
    )


def _invalid_decision(frame_id: int = 5) -> RecyclingDecision:
    return RecyclingDecision(
        status="INVALID / UNKNOWN",
        is_valid=False,
        primary_material=None,
        primary_confidence=0.0,
        primary_detection=None,
        detections=[],
        confidence_threshold=0.35,
        fps=30.0,
        inference_time_ms=10.0,
        frame_id=frame_id,
    )


class _CameraStub:
    """Camera stand-in returning a scripted sequence of decisions."""

    def __init__(self, decisions: List[RecyclingDecision]) -> None:
        self._decisions = list(decisions)
        self.frame_count = 100
        self.is_sample_mode = False
        self.calls = 0
        self._frame = np.zeros((16, 16, 3), dtype=np.uint8)

    def get_current_frame_and_decision(self, requested_frame_id=None):
        self.calls += 1
        index = min(self.calls - 1, len(self._decisions) - 1)
        decision = self._decisions[index]
        self.frame_count = decision.frame_id
        return self._frame, self._frame, decision


class _WeightStub:
    """Weight provider stub returning a fixed (real) reading."""

    def __init__(self, grams: float = 42.5, available: bool = True) -> None:
        self._grams = grams
        self._available = available

    def get_weight(self, detected_polymer=None):
        from plasticsense.hardware.base import WeightReading

        if not self._available:
            from plasticsense.hardware.base import WeightUnavailableError

            raise WeightUnavailableError("No weight telemetry received yet.")
        return WeightReading(
            weight_grams=self._grams,
            weight_kg=self._grams / 1000.0,
            is_mock=False,
            sensor_connected=True,
            unit="g",
            timestamp=time.time(),
        )

    def is_connected(self) -> bool:
        return self._available

    def get_status(self) -> Dict[str, Any]:
        return {"details": "stub", "mode": "stub"}

    def snapshot(self) -> Dict[str, Any]:
        if not self._available:
            return {
                "available": False,
                "weight_grams": None,
                "age_s": None,
                "is_mock": False,
                "unit": "g",
                "status_text": "No weight telemetry received yet.",
            }
        return {
            "available": True,
            "weight_grams": self._grams,
            "age_s": 0.1,
            "is_mock": False,
            "unit": "g",
            "status_text": f"{self._grams:.1f} g",
        }


class _SilentESP32(BaseESP32Interface):
    """ESP32 that never acknowledges a route command."""

    def __init__(self) -> None:
        self.calls: List[Any] = []
        self.last_route_failure = "timeout after 15.0s waiting for ROUTE_COMPLETE"

    def is_connected(self) -> bool:
        return True

    def send_route_command(self, polymer_code: str, category: str, bin_id: str) -> bool:
        self.calls.append((polymer_code, category, bin_id))
        return False

    def get_status(self) -> Dict[str, Any]:
        return {"connected": True, "mode": "Serial", "port": "/dev/ttyUSB1"}


@pytest.fixture
def worker_factory():
    """Creates started IR session workers and stops them after the test."""
    workers: List[IrIntakeSessionWorker] = []

    def _factory(camera, weight_provider=None) -> IrIntakeSessionWorker:
        worker = IrIntakeSessionWorker(
            camera=camera,
            weight_provider=weight_provider or _WeightStub(),
        )
        worker.start()
        workers.append(worker)
        return worker

    yield _factory

    for worker in workers:
        worker.stop()


# ---------------------------------------------------------------------------
# IR polarity (active LOW)
# ---------------------------------------------------------------------------
def test_ir_level_polarity_is_active_low():
    """LOW (0) means an object is present, HIGH (1) means the beam is clear."""
    assert ESP32SerialController.ir_level_to_detected(0) is True
    assert ESP32SerialController.ir_level_to_detected(1) is False


def test_raw_ir_level_line_is_translated_to_object_state():
    esp = ESP32SerialController(port=None)
    events: List[bool] = []
    esp.set_ir_callback(events.append)

    esp._handle_line("IR_STATE: 0")   # LOW -> object detected
    esp._handle_line("IR_STATE: 1")   # HIGH -> beam clear

    assert events == [True, False]
    assert esp.get_ir_state()["raw_level"] == 1
    assert esp.get_ir_state()["object_present"] is False


def test_semantic_ir_events_match_the_raw_level():
    esp = ESP32SerialController(port=None)
    events: List[bool] = []
    esp.set_ir_callback(events.append)

    esp._handle_line("OBJECT_DETECTED")
    esp._handle_line("NO_OBJECT")

    assert events == [True, False]


def test_level_plus_event_pair_is_one_edge():
    """The firmware prints the raw level AND the semantic event for the same
    edge: the callback must fire exactly once per physical edge."""
    esp = ESP32SerialController(port=None)
    events: List[bool] = []
    esp.set_ir_callback(events.append)

    esp._handle_line("IR_STATE: 0")
    esp._handle_line("OBJECT_DETECTED")
    esp._handle_line("IR_STATE: 1")
    esp._handle_line("NO_OBJECT")

    assert events == [True, False]


def test_malformed_ir_state_line_is_ignored():
    esp = ESP32SerialController(port=None)
    events: List[bool] = []
    esp.set_ir_callback(events.append)

    esp._handle_line("IR_STATE: high")

    assert events == []


# ---------------------------------------------------------------------------
# Intake sessions: one per trigger, never cancelled by a transition
# ---------------------------------------------------------------------------
def _wait_for_staged(worker: IrIntakeSessionWorker, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pending = worker.get_pending_item()
        if pending is not None:
            return pending
        time.sleep(0.01)
    return None


def test_ir_trigger_starts_one_session_and_stages_the_detection(worker_factory):
    camera = _CameraStub([_valid_decision(frame_id=200)])
    worker = worker_factory(camera)

    worker.on_ir_event(True)
    pending = _wait_for_staged(worker)

    assert pending is not None
    assert pending.material == "HDPE"
    assert pending.session_id.startswith("IRS-")
    assert worker.get_state()["sessions_started"] == 1
    assert worker.get_state()["session_state"] == SESSION_STAGED


def test_high_transition_does_not_cancel_the_running_session(worker_factory):
    """A LOW/HIGH transition must never cancel or reset a started session."""
    camera = _CameraStub([_invalid_decision(frame_id=101), _valid_decision(frame_id=102)])
    worker = worker_factory(camera)

    worker.on_ir_event(True)
    # The object is removed while the session is still looking for a
    # detection: the session must keep running.
    worker.on_ir_event(False)

    pending = _wait_for_staged(worker)
    assert pending is not None, "the session was cancelled by the HIGH transition"
    assert pending.material == "HDPE"
    assert worker.get_state()["session_state"] == SESSION_STAGED


def test_high_transition_keeps_the_staged_item_available(worker_factory):
    camera = _CameraStub([_valid_decision(frame_id=300)])
    worker = worker_factory(camera)

    worker.on_ir_event(True)
    pending = _wait_for_staged(worker)
    assert pending is not None

    worker.on_ir_event(False)

    assert worker.get_pending_item() is not None
    assert worker.get_pending(pending.session_id) is not None


def test_duplicate_trigger_is_ignored_while_a_session_runs(worker_factory):
    """A second trigger while a session is running must not overlap it."""
    camera = _CameraStub([_invalid_decision(frame_id=401)])
    worker = worker_factory(camera)

    worker.on_ir_event(True)
    worker.on_ir_event(True)
    worker.on_ir_event(True)

    state = worker.get_state()
    assert state["sessions_started"] == 1
    assert state["triggers_ignored"] == 2
    assert state["session_state"] == SESSION_STAGING


def test_ir_detection_never_actuates(worker_factory, tmp_path: Path):
    """Staging an item must not route, actuate or record anything."""
    camera = _CameraStub([_valid_decision(frame_id=500)])
    esp32 = MockESP32Controller()
    storage = StorageManager(tmp_path / "no-write.db", auto_seed_demo=False)
    worker = worker_factory(camera)

    worker.on_ir_event(True)
    pending = _wait_for_staged(worker)

    assert pending is not None
    assert esp32.command_log == []          # no route command was sent
    assert storage.count_records() == 0     # nothing was recorded


def test_staged_item_keeps_detection_material_and_weight(worker_factory):
    camera = _CameraStub([_valid_decision(frame_id=600)])
    worker = worker_factory(camera, _WeightStub(grams=37.5))

    worker.on_ir_event(True)
    pending = _wait_for_staged(worker)

    assert pending is not None
    assert pending.material == "HDPE"
    assert pending.confidence == pytest.approx(0.636)
    assert pending.weight_grams == pytest.approx(37.5)
    assert pending.weight_available is True
    assert pending.weight_is_mock is False


def test_staged_item_reports_missing_weight_instead_of_fabricating(worker_factory):
    camera = _CameraStub([_valid_decision(frame_id=650)])
    worker = worker_factory(camera, _WeightStub(available=False))

    worker.on_ir_event(True)
    pending = _wait_for_staged(worker)

    assert pending is not None
    assert pending.weight_grams is None
    assert pending.weight_available is False
    assert pending.weight_status


# ---------------------------------------------------------------------------
# Confirmation is the only actuation: pipeline behaviour
# ---------------------------------------------------------------------------
def _pipeline(tmp_path: Path, staged, esp32, weight_provider=None):
    storage = StorageManager(tmp_path / "db.sqlite", auto_seed_demo=False)
    pipeline = IntakePipelineService(
        camera_service=_CameraStub([_valid_decision(frame_id=700)]),
        storage_manager=storage,
        weight_provider=weight_provider or _WeightStub(),
        esp32_controller=esp32,
    )
    return pipeline, storage


def _staged_item(decision: Optional[RecyclingDecision] = None):
    """Stages an item through a real IR session. The worker is stopped
    afterwards; the staged item stays available for the confirmation."""
    camera = _CameraStub([decision or _valid_decision(frame_id=800)])
    worker = IrIntakeSessionWorker(camera=camera, weight_provider=_WeightStub())
    worker.start()
    try:
        worker.on_ir_event(True)
        pending = _wait_for_staged(worker)
    finally:
        worker.stop()
    assert pending is not None
    return pending


def test_confirming_a_staged_item_routes_and_records_exactly_once(tmp_path: Path):
    pending = _staged_item()
    esp32 = MockESP32Controller()
    pipeline, storage = _pipeline(tmp_path, pending, esp32)

    result = pipeline.process_current_item(staged=pending)

    assert result.success is True
    assert result.polymer_code == "HDPE"
    assert len(esp32.command_log) == 2  # route command + points push
    assert esp32.command_log[0]["command_string"] == "ROUTE:HDPE:2:Mechanical"
    assert storage.count_records() == 1


def test_confirmation_without_route_acknowledgement_records_nothing(tmp_path: Path):
    pending = _staged_item()
    esp32 = _SilentESP32()
    pipeline, storage = _pipeline(tmp_path, pending, esp32)

    with pytest.raises(RuntimeError, match="ROUTE_COMPLETE"):
        pipeline.process_current_item(staged=pending)

    assert storage.count_records() == 0
    assert len(esp32.calls) == 1  # the command was sent, but never acknowledged


def test_confirmation_with_unavailable_weight_never_actuates(tmp_path: Path):
    """A staged item must still be weighed for real at confirmation time."""
    pending = _staged_item()
    esp32 = MockESP32Controller()
    pipeline, storage = _pipeline(
        tmp_path, pending, esp32, weight_provider=_WeightStub(available=False)
    )

    result = pipeline.process_current_item(staged=pending)

    assert result.success is False
    assert result.error == "weight_unavailable"
    assert result.weight_grams is None
    assert esp32.command_log == []
    assert storage.count_records() == 0


def test_confirmation_records_the_real_weight_not_a_demo_value(tmp_path: Path):
    pending = _staged_item()
    esp32 = MockESP32Controller()
    pipeline, storage = _pipeline(
        tmp_path, pending, esp32, weight_provider=_WeightStub(grams=51.25)
    )

    result = pipeline.process_current_item(staged=pending)

    assert result.success is True
    assert result.weight_grams == pytest.approx(51.25)
    assert result.is_mock_weight is False
    assert storage.get_recent_history()[0]["is_demo"] == 0


def test_stale_serial_weight_blocks_the_confirmation(tmp_path: Path):
    """Real telemetry only: a stale HX711 reading fails the intake closed."""
    class _StaleController:
        def is_connected(self) -> bool:
            return True

        def get_latest_weight(self):
            return {
                "weight_grams": 30.0,
                "timestamp": time.time() - 120.0,
                "age_s": 120.0,
                "fresh": False,
                "seq": 3,
                "rejected_count": 0,
            }

    pending = _staged_item()
    esp32 = MockESP32Controller()
    pipeline, storage = _pipeline(
        tmp_path,
        pending,
        esp32,
        weight_provider=SerialTelemetryWeightProvider(_StaleController()),
    )

    result = pipeline.process_current_item(staged=pending)

    assert result.success is False
    assert "stale" in result.status_message
    assert esp32.command_log == []
    assert storage.count_records() == 0


# ---------------------------------------------------------------------------
# API level: confirmation flow, idempotency, lock cleanup
# ---------------------------------------------------------------------------
def _make_app(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("plasticsense.storage.db.DB_PATH", tmp_path / "api.sqlite")
    return create_app()


def _patch_camera(app, decision: RecyclingDecision):
    camera = app.state.camera_service
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    def _current(requested_frame_id=None):
        return frame, frame, decision

    camera.get_current_frame_and_decision = _current  # type: ignore[assignment]
    return camera


def test_api_confirm_after_ir_session_is_not_blocked(tmp_path: Path, monkeypatch):
    """The old failure: 'An intake transaction is already in progress.' — the
    confirmation must succeed right after an IR intake session."""
    app = _make_app(tmp_path, monkeypatch)
    decision = _valid_decision(frame_id=9000)
    _patch_camera(app, decision)

    with TestClient(app) as client:
        worker = app.state.ir_session_worker
        worker.on_ir_event(True)
        pending = _wait_for_staged(worker)
        assert pending is not None

        response = client.post(
            "/api/intake/process",
            json={"frame_id": decision.frame_id, "session_id": pending.session_id},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["polymer_code"] == "HDPE"
    assert "already in progress" not in response.text


def test_api_confirm_without_session_id_uses_the_staged_item(tmp_path: Path, monkeypatch):
    """The operator may confirm before the dashboard polled the staged item:
    the intake must still process the IR-staged item and release it."""
    app = _make_app(tmp_path, monkeypatch)
    decision = _valid_decision(frame_id=9050)
    _patch_camera(app, decision)

    with TestClient(app) as client:
        worker = app.state.ir_session_worker
        worker.on_ir_event(True)
        pending = _wait_for_staged(worker)
        assert pending is not None

        response = client.post("/api/intake/process", json={"frame_id": decision.frame_id})

        assert response.status_code == 200, response.text
        assert response.json()["success"] is True
        # The staged item was consumed by the recorded intake.
        assert worker.get_pending_item() is None


def test_api_live_detection_exposes_the_staged_item(tmp_path: Path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    decision = _valid_decision(frame_id=9100)
    _patch_camera(app, decision)

    with TestClient(app) as client:
        worker = app.state.ir_session_worker
        worker.on_ir_event(True)
        pending = _wait_for_staged(worker)
        assert pending is not None

        response = client.get("/api/live-detection")

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == pending.session_id
    assert body["pending"]["material"] == "HDPE"
    assert body["primary_material"] == "HDPE"
    assert body["is_valid"] is True


def test_api_repeated_request_id_does_not_record_twice(tmp_path: Path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    _patch_camera(app, _valid_decision(frame_id=9200))
    storage = app.state.storage
    before = storage.count_records()

    with TestClient(app) as client:
        first = client.post(
            "/api/intake/process",
            json={"frame_id": 9200, "request_id": "req-abc"},
        )
        second = client.post(
            "/api/intake/process",
            json={"frame_id": 9200, "request_id": "req-abc"},
        )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["transaction_id"] == second.json()["transaction_id"]
    assert storage.count_records() == before + 1


def test_api_failed_route_releases_the_lock_for_a_safe_retry(tmp_path: Path, monkeypatch):
    """A failed routing must release the intake lock: the retry has to work
    and must not create a duplicate record."""
    app = _make_app(tmp_path, monkeypatch)
    _patch_camera(app, _valid_decision(frame_id=9300))
    storage = app.state.storage
    before = storage.count_records()

    class _Failing:
        def __init__(self) -> None:
            self.last_route_failure = "ERROR:SERVO_POWER_NOT_READY"

        def is_connected(self) -> bool:
            return True

        def send_route_command(self, polymer_code, category, bin_id) -> bool:
            return False

        def get_status(self):
            return {"connected": True, "mode": "Serial", "port": "/dev/ttyUSB1"}

    pipeline = app.state.pipeline_service
    original_esp32 = pipeline.esp32
    pipeline.esp32 = _Failing()

    with TestClient(app) as client:
        failed = client.post("/api/intake/process", json={"frame_id": 9300})
        assert failed.status_code == 503
        assert "ROUTE_COMPLETE" in failed.json()["detail"]
        assert "already in progress" not in failed.json()["detail"]

        # Safe retry: the lock was released, so the request is accepted.
        pipeline.esp32 = original_esp32
        retried = client.post("/api/intake/process", json={"frame_id": 9300})

    assert retried.status_code == 200, retried.text
    assert retried.json()["success"] is True
    assert storage.count_records() == before + 1


def test_api_unknown_session_id_is_rejected_clearly(tmp_path: Path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    _patch_camera(app, _valid_decision(frame_id=9400))

    with TestClient(app) as client:
        response = client.post(
            "/api/intake/process",
            json={"frame_id": 9400, "session_id": "IRS-NOPE"},
        )

    assert response.status_code == 409
    assert "staged IR item" in response.json()["detail"]
