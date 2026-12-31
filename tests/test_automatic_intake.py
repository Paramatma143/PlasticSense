"""Automatic IR intake: acceptance gates, exactly-once routing and app wiring.

These tests use scripted camera/weight stubs and a callback spy. No serial
port, servo or real load cell is touched.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml.decision import BoundingBox, Detection, RecyclingDecision
from plasticsense.app import create_app
from plasticsense.hardware.base import WeightReading, WeightUnavailableError
from plasticsense.services.ir_intake import (
    AUTO_STATE_ACCEPTED,
    AUTO_STATE_HARDWARE_ERROR,
    AUTO_STATE_REJECTED,
    IrIntakeSessionWorker,
    SESSION_IDLE,
)


class _CameraStub:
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
    def __init__(
        self,
        grams: float = 42.5,
        available: bool = True,
        sequence: Optional[List[float]] = None,
        is_mock: bool = False,
    ) -> None:
        self._grams = grams
        self._available = available
        self._sequence = list(sequence) if sequence else None
        self._index = 0
        self._is_mock = is_mock

    def get_weight(self, detected_polymer=None):
        if not self._available:
            raise WeightUnavailableError("No weight telemetry received yet.")
        grams = self._grams
        if self._sequence:
            grams = self._sequence[min(self._index, len(self._sequence) - 1)]
            self._index += 1
        return WeightReading(
            weight_grams=grams,
            weight_kg=grams / 1000.0,
            is_mock=self._is_mock,
            sensor_connected=not self._is_mock,
            unit="g",
            timestamp=time.time(),
        )

    def is_connected(self) -> bool:
        return self._available

    def get_status(self) -> Dict[str, Any]:
        return {"details": "stub", "mode": "stub"}

    def snapshot(self) -> Dict[str, Any]:
        return {
            "available": self._available,
            "weight_grams": self._grams if self._available else None,
            "age_s": 0.1 if self._available else None,
            "is_mock": self._is_mock,
            "unit": "g",
            "status_text": "stub",
        }


def _valid_decision(
    material: str = "HDPE",
    frame_id: int = 200,
    confidence: float = 0.636,
) -> RecyclingDecision:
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


def _invalid_decision(frame_id: int = 200) -> RecyclingDecision:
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


def _result(**overrides: Any) -> SimpleNamespace:
    values = {
        "success": True,
        "is_rejected": False,
        "transaction_id": "TX-AUTO-1",
        "status_message": "Accepted and routed.",
        "bin_id": "2",
        "reward_formatted": "₹1.00",
        "error": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _wait_for_state(worker: IrIntakeSessionWorker, states, timeout: float = 3.0):
    if isinstance(states, str):
        states = {states}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = worker.get_auto_status()
        if status["state"] in states:
            return status
        time.sleep(0.01)
    return worker.get_auto_status()


class _WorkerHarness:
    def __init__(self, decisions, weight=None, callback=None, **kwargs) -> None:
        self.worker = IrIntakeSessionWorker(
            camera=_CameraStub(decisions),
            weight_provider=weight or _WeightStub(),
            auto_process=callback,
            poll_interval=0.01,
            **kwargs,
        )
        self.worker.start()

    def close(self) -> None:
        self.worker.stop()


@pytest.fixture
def harness():
    workers: List[_WorkerHarness] = []

    def _factory(decisions, weight=None, callback=None, **kwargs):
        item = _WorkerHarness(decisions, weight=weight, callback=callback, **kwargs)
        workers.append(item)
        return item

    yield _factory

    for item in workers:
        item.close()


def test_supported_polymer_is_accepted_and_callback_runs_once(harness):
    calls = []

    def callback(staged, reading):
        calls.append((staged, reading))
        return _result()

    item = harness([_valid_decision("HDPE", 201)], _WeightStub(42.5), callback)
    item.worker.on_ir_event(True)

    status = _wait_for_state(item.worker, AUTO_STATE_ACCEPTED)
    assert status["state"] == AUTO_STATE_ACCEPTED
    assert status["material"] == "HDPE"
    assert status["weight_grams"] == pytest.approx(42.5)
    assert status["transaction_id"] == "TX-AUTO-1"
    assert len(calls) == 1
    assert calls[0][1].weight_grams == pytest.approx(42.5)
    assert item.worker.get_pending_item() is None
    assert item.worker.get_state()["session_state"] == SESSION_IDLE
    assert item.worker.get_auto_status()["enabled"] is True


def test_unsupported_polymer_is_rejected_without_routing(harness):
    calls = []
    item = harness(
        [_valid_decision("PLA", 202)],
        _WeightStub(42.5),
        lambda staged, reading: calls.append(staged) or _result(),
    )
    item.worker.on_ir_event(True)

    status = _wait_for_state(item.worker, AUTO_STATE_REJECTED)
    assert status["state"] == AUTO_STATE_REJECTED
    assert status["material"] == "PLA"
    assert calls == []
    assert item.worker.get_pending_item() is None


def test_no_supported_detection_times_out_to_rejected(harness):
    calls = []
    item = harness(
        [_invalid_decision(203)],
        _WeightStub(42.5),
        lambda staged, reading: calls.append(staged) or _result(),
        detection_timeout=0.15,
    )
    item.worker.on_ir_event(True)

    status = _wait_for_state(item.worker, AUTO_STATE_REJECTED)
    assert status["state"] == AUTO_STATE_REJECTED
    assert calls == []
    assert item.worker.get_pending_item() is None


def test_missing_weight_is_hardware_error_not_a_transaction(harness):
    calls = []
    item = harness(
        [_valid_decision("HDPE", 204)],
        _WeightStub(available=False),
        lambda staged, reading: calls.append(staged) or _result(),
    )
    item.worker.on_ir_event(True)

    status = _wait_for_state(item.worker, AUTO_STATE_HARDWARE_ERROR)
    assert status["state"] == AUTO_STATE_HARDWARE_ERROR
    assert calls == []
    assert item.worker.get_pending_item() is None


def test_unstable_weight_is_rejected_without_routing(harness):
    calls = []
    item = harness(
        [_valid_decision("HDPE", 205)],
        _WeightStub(sequence=[10.0, 30.0]),
        lambda staged, reading: calls.append(staged) or _result(),
        weight_samples=2,
        weight_interval_s=0.05,
        weight_timeout_s=0.5,
        weight_tolerance_g=1.0,
    )
    item.worker.on_ir_event(True)

    status = _wait_for_state(item.worker, AUTO_STATE_REJECTED)
    assert status["state"] == AUTO_STATE_REJECTED
    assert calls == []
    assert item.worker.get_pending_item() is None


def test_below_minimum_real_load_is_rejected(harness):
    calls = []
    item = harness(
        [_valid_decision("HDPE", 206)],
        _WeightStub(grams=0.2, is_mock=False),
        lambda staged, reading: calls.append(staged) or _result(),
    )
    item.worker.on_ir_event(True)

    status = _wait_for_state(item.worker, AUTO_STATE_REJECTED)
    assert status["state"] == AUTO_STATE_REJECTED
    assert status["weight_grams"] == pytest.approx(0.2)
    assert calls == []


def test_callback_exception_is_hardware_error_and_releases_item(harness):
    def callback(staged, reading):
        raise RuntimeError("route acknowledgement lost")

    item = harness([_valid_decision("HDPE", 207)], _WeightStub(42.5), callback)
    item.worker.on_ir_event(True)

    status = _wait_for_state(item.worker, AUTO_STATE_HARDWARE_ERROR)
    assert status["state"] == AUTO_STATE_HARDWARE_ERROR
    assert "route acknowledgement lost" in status["message"]
    assert item.worker.get_pending_item() is None


def test_pipeline_reported_route_failure_is_hardware_error(harness):
    item = harness(
        [_valid_decision("HDPE", 209)],
        _WeightStub(42.5),
        lambda staged, reading: _result(
            success=False,
            transaction_id=None,
            status_message="Route acknowledgement timeout.",
            bin_id=None,
            reward_formatted=None,
            error="route_timeout",
        ),
    )
    item.worker.on_ir_event(True)

    status = _wait_for_state(item.worker, AUTO_STATE_HARDWARE_ERROR)
    assert status["state"] == AUTO_STATE_HARDWARE_ERROR
    assert status["error"] == "route_timeout"
    assert item.worker.get_pending_item() is None


def test_pipeline_reported_rejection_is_reported_without_reward(harness):
    item = harness(
        [_valid_decision("HDPE", 210)],
        _WeightStub(42.5),
        lambda staged, reading: _result(
            is_rejected=True,
            status_message="Rejected by the intake policy.",
            reward_formatted="₹0.00",
        ),
    )
    item.worker.on_ir_event(True)

    status = _wait_for_state(item.worker, AUTO_STATE_REJECTED)
    assert status["state"] == AUTO_STATE_REJECTED
    assert status["reward_formatted"] == "₹0.00"
    assert item.worker.get_pending_item() is None


def test_repeated_object_present_never_starts_a_second_intake(harness):
    calls = []

    def callback(staged, reading):
        calls.append(staged)
        time.sleep(0.15)
        return _result()

    item = harness([_valid_decision("HDPE", 208)], _WeightStub(42.5), callback)
    item.worker.on_ir_event(True)
    item.worker.on_ir_event(True)
    item.worker.on_ir_event(True)

    _wait_for_state(item.worker, AUTO_STATE_ACCEPTED)
    time.sleep(0.2)
    state = item.worker.get_state()
    assert len(calls) == 1
    assert state["sessions_started"] == 1
    assert state["triggers_ignored"] >= 2
    assert state["session_state"] == SESSION_IDLE


def test_app_automatic_mode_routes_and_exposes_status(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("plasticsense.storage.db.DB_PATH", tmp_path / "auto.sqlite")
    app = create_app(auto_intake=True)
    decision = _valid_decision("HDPE", 9900)
    camera = app.state.camera_service
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    def _current(requested_frame_id=None):
        return frame, frame, decision

    camera.get_current_frame_and_decision = _current  # type: ignore[assignment]

    with TestClient(app) as client:
        worker = app.state.ir_session_worker
        assert worker.auto_process is not None
        records_before = app.state.storage.count_records()
        initial = client.get("/api/intake/auto-status")
        assert initial.status_code == 200
        assert initial.json()["enabled"] is True

        worker.on_ir_event(True)
        status = _wait_for_state(
            worker, {AUTO_STATE_ACCEPTED, AUTO_STATE_REJECTED, AUTO_STATE_HARDWARE_ERROR}
        )

        assert status["state"] == AUTO_STATE_ACCEPTED, status
        assert status["material"] == "HDPE"
        assert status["transaction_id"]

        endpoint = client.get("/api/intake/auto-status").json()
        assert endpoint["state"] == AUTO_STATE_ACCEPTED
        live = client.get("/api/live-detection").json()
        assert live["auto_intake"]["state"] == AUTO_STATE_ACCEPTED
        dashboard = client.get("/api/dashboard").json()
        assert dashboard["auto_intake"]["state"] == AUTO_STATE_ACCEPTED
        assert app.state.storage.count_records() == records_before + 1


def test_dashboard_uses_automatic_status_instead_of_manual_button():
    root = Path(__file__).resolve().parents[1]
    html = (root / "plasticsense" / "templates" / "index.html").read_text()
    js = (root / "plasticsense" / "static" / "js" / "app.js").read_text()

    assert 'id="btn-process-item"' not in html
    assert 'id="auto-status-text"' in html
    assert "/api/intake/auto-status" in js
    assert "detection, weighing and routing happen automatically" in html.lower()
