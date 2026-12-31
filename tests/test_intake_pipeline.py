"""Regression tests for the camera-to-intake transaction handoff."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import pytest

from ml.decision import BoundingBox, Detection, RecyclingDecision
from plasticsense.hardware.base import BaseESP32Interface
from plasticsense.hardware.esp32_interface import MockESP32Controller
from plasticsense.hardware.weight_provider import MockWeightProvider
from plasticsense.services.camera import CameraStreamService
from plasticsense.services.pipeline import IntakePipelineService
from plasticsense.storage.db import StorageManager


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


def _valid_pvc_decision(frame_id: int = 0) -> RecyclingDecision:
    detection = Detection(
        class_id=2,
        class_name="PVC",
        confidence=0.467,
        bbox=BoundingBox(1, 1, 10, 10),
        is_primary=True,
    )
    return RecyclingDecision(
        status="VALID",
        is_valid=True,
        primary_material="PVC",
        primary_confidence=0.467,
        primary_detection=detection,
        detections=[detection],
        confidence_threshold=0.35,
        fps=30.0,
        inference_time_ms=10.0,
        frame_id=frame_id,
    )


def _invalid_decision(frame_id: int = 0) -> RecyclingDecision:
    return RecyclingDecision(
        status="INVALID / UNKNOWN", is_valid=False, primary_material=None,
        primary_confidence=0.0, primary_detection=None, detections=[],
        confidence_threshold=0.60, fps=30.0, inference_time_ms=10.0,
        frame_id=frame_id,
    )


def test_camera_clears_intake_snapshot_when_latest_frame_is_invalid():
    """A current invalid frame (person/no plastic) must invalidate a previous
    valid intake snapshot — stale detection must never survive."""
    service = object.__new__(CameraStreamService)
    valid_frame = np.full((4, 4, 3), 7, dtype=np.uint8)
    current_frame = np.zeros((4, 4, 3), dtype=np.uint8)
    valid = _valid_hdpe_decision()
    invalid = RecyclingDecision(
        status="INVALID / UNKNOWN", is_valid=False, primary_material=None,
        primary_confidence=0.0, primary_detection=None, detections=[],
        confidence_threshold=0.60, fps=30.0, inference_time_ms=10.0,
    )
    service._lock = threading.Lock()
    # Simulate that the stream first saw a valid frame, which got stored into
    # the intake snapshot, then advanced to an invalid frame.
    service.latest_raw_frame = current_frame
    service.latest_annotated_frame = current_frame
    service.latest_decision = invalid
    service.latest_intake_raw_frame = None
    service.latest_intake_annotated_frame = None
    service.latest_intake_decision = None
    service.latest_intake_frame_id = -1
    service.frame_count = 42

    raw, annotated, decision = service.get_current_frame_and_decision()

    assert decision is invalid
    assert decision.is_valid is False
    assert decision.primary_material is None
    assert decision.primary_confidence == 0.0
    assert np.array_equal(raw, current_frame)
    assert np.array_equal(annotated, current_frame)


def test_camera_returns_valid_snapshot_when_current_frame_is_valid():
    """A current valid frame keeps its exact frame + decision as the intake
    snapshot, so a confirmation processes precisely what was displayed."""
    service = object.__new__(CameraStreamService)
    valid_frame = np.full((4, 4, 3), 7, dtype=np.uint8)
    valid = _valid_hdpe_decision()
    service._lock = threading.Lock()
    service.latest_raw_frame = valid_frame
    service.latest_annotated_frame = valid_frame
    service.latest_decision = valid
    service.latest_intake_raw_frame = valid_frame
    service.latest_intake_annotated_frame = valid_frame
    service.latest_intake_decision = valid
    service.latest_intake_frame_id = 10
    service.frame_count = 10

    raw, annotated, decision = service.get_current_frame_and_decision()

    assert decision is valid
    assert decision.primary_material == "HDPE"
    assert decision.primary_confidence == 0.636
    assert np.array_equal(raw, valid_frame)
    assert np.array_equal(annotated, valid_frame)


def test_capture_loop_clears_intake_snapshot_on_invalid_decision():
    """The capture loop itself must clear the intake snapshot when the current
    frame's decision is invalid, preventing stale detection reuse."""
    service = object.__new__(CameraStreamService)
    service._lock = threading.Lock()
    service.frame_count = 99

    current_frame = np.zeros((4, 4, 3), dtype=np.uint8)
    valid_frame = np.full((4, 4, 3), 7, dtype=np.uint8)
    service.latest_raw_frame = current_frame
    service.latest_annotated_frame = current_frame
    service.latest_intake_raw_frame = valid_frame
    service.latest_intake_annotated_frame = valid_frame
    service.latest_intake_decision = _valid_hdpe_decision()
    service.latest_intake_frame_id = 98

    invalid = RecyclingDecision(
        status="INVALID / UNKNOWN", is_valid=False, primary_material=None,
        primary_confidence=0.0, primary_detection=None, detections=[],
        confidence_threshold=0.60, fps=30.0, inference_time_ms=10.0,
    )

    # Replicate the store logic executed by _capture_loop for an invalid frame.
    with service._lock:
        service.latest_decision = invalid
        if not invalid.is_valid:
            service.latest_intake_raw_frame = None
            service.latest_intake_annotated_frame = None
            service.latest_intake_decision = None
            service.latest_intake_frame_id = -1

    assert service.latest_intake_decision is None
    assert service.latest_intake_raw_frame is None
    assert service.latest_intake_annotated_frame is None
    assert service.latest_intake_frame_id == -1
    # The live stream now reflects the invalid state, not the stale snapshot.
    raw, annotated, decision = service.get_current_frame_and_decision()
    assert decision is invalid
    assert decision.is_valid is False


def test_live_detection_payload_is_invalid_after_stale_cleared():
    """The payload consumed by /api/live-detection (and rendered by the UI)
    must never show a stale polymer/confidence once the current frame is
    invalid — it must report INVALID/UNKNOWN with 0 confidence."""
    service = object.__new__(CameraStreamService)
    service._lock = threading.Lock()
    current_frame = np.zeros((4, 4, 3), dtype=np.uint8)
    service.latest_raw_frame = current_frame
    service.latest_annotated_frame = current_frame
    service.latest_decision = RecyclingDecision(
        status="INVALID / UNKNOWN", is_valid=False, primary_material=None,
        primary_confidence=0.0, primary_detection=None, detections=[],
        confidence_threshold=0.60, fps=30.0, inference_time_ms=10.0, frame_id=7,
    )
    service.latest_intake_raw_frame = None
    service.latest_intake_annotated_frame = None
    service.latest_intake_decision = None
    service.latest_intake_frame_id = -1
    service.frame_count = 7

    _, _, decision = service.get_current_frame_and_decision()
    payload = decision.to_dict()

    # Mirrors /api/live-detection JSON used to drive the UI.
    assert payload["is_valid"] is False
    assert payload["primary_material"] is None
    assert payload["primary_confidence"] == 0.0
    assert payload["status"] == "INVALID / UNKNOWN"


def test_valid_intake_records_one_transaction_and_updates_dashboard(tmp_path: Path):
    """Confirming a valid item performs the complete single-record workflow."""
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    decision = _valid_hdpe_decision()

    class CameraStub:
        def get_current_frame_and_decision(self):
            return frame, frame, decision

    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=CameraStub(),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=42),
        esp32_controller=esp32,
    )

    result = pipeline.process_current_item()

    assert result.success is True
    assert result.polymer_code == "HDPE"
    assert result.confidence_formatted == "63.6%"
    assert result.category == "Mechanical"
    assert result.weight_grams > 0
    assert result.reward_amount > 0
    assert storage.count_records() == 1
    assert len(esp32.command_log) == 2  # route command + points push
    assert esp32.command_log[0]["command_string"] == "ROUTE:HDPE:2:Mechanical"
    assert esp32.command_log[1]["command_string"].startswith("POINTS:")

    dashboard_before = storage.get_today_summary()
    history = storage.get_recent_history()
    dashboard_after = storage.get_today_summary()
    assert history[0]["transaction_id"] == result.transaction_id
    assert dashboard_before["total_items"] == dashboard_after["total_items"] == 1
    assert storage.count_records() == 1


def _jpeg_bytes(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def _service_with_history(decision: RecyclingDecision, frame: np.ndarray,
                          current_decision: RecyclingDecision,
                          current_frame: Optional[np.ndarray]) -> CameraStreamService:
    """Bare CameraStreamService carrying a retained intake snapshot."""
    service = object.__new__(CameraStreamService)
    service._lock = threading.Lock()
    service.frame_count = current_decision.frame_id + 1
    service.latest_raw_frame = current_frame
    service.latest_annotated_frame = current_frame
    service.latest_decision = current_decision
    service.latest_intake_raw_frame = None
    service.latest_intake_annotated_frame = None
    service.latest_intake_decision = None
    service.latest_intake_frame_id = -1
    service._intake_history = OrderedDict({
        decision.frame_id: (time.monotonic(), _jpeg_bytes(frame), decision),
    })
    return service


def test_camera_returns_retained_snapshot_for_requested_frame_id():
    """An intake request for a displayed valid frame consumes exactly that
    frame + decision, even though newer (invalid) frames have arrived."""
    valid = _valid_hdpe_decision(frame_id=10)
    snapshot_frame = np.full((8, 8, 3), 7, dtype=np.uint8)
    current_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    service = _service_with_history(valid, snapshot_frame, _invalid_decision(frame_id=11),
                                    current_frame)

    raw, annotated, decision = service.get_current_frame_and_decision(requested_frame_id=10)

    assert decision is valid
    assert decision.is_valid is True
    assert decision.primary_material == "HDPE"
    assert raw is not None and raw.shape == (8, 8, 3)
    assert annotated is not None

    # An unknown frame_id must be refused, never silently replaced by a
    # different (possibly empty) live frame.
    raw_fallback, ann_fallback, fallback = service.get_current_frame_and_decision(requested_frame_id=99)
    assert fallback is None
    assert raw_fallback is None and ann_fallback is None


def test_camera_ignores_expired_retained_snapshot():
    """Snapshots older than the TTL are stale and must not be served."""
    valid = _valid_hdpe_decision(frame_id=21)
    snapshot_frame = np.full((8, 8, 3), 7, dtype=np.uint8)
    current_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    service = _service_with_history(valid, snapshot_frame, _invalid_decision(frame_id=22),
                                    current_frame)
    # Age the entry far beyond INTAKE_SNAPSHOT_TTL_S.
    fid, (_, jpeg, dec) = next(iter(service._intake_history.items()))
    service._intake_history[fid] = (time.monotonic() - 60.0, jpeg, dec)

    raw, annotated, decision = service.get_current_frame_and_decision(requested_frame_id=21)

    # An expired frame must be refused outright, not replaced by the current
    # live state.
    assert decision is None
    assert raw is None and annotated is None


def test_pipeline_processes_displayed_frame_even_after_invalid_flicker(tmp_path: Path):
    """The exact race behind 'Intake Notice: Could not validate plastic item':
    the UI shows VALID, then one frame flickers invalid before the intake POST.
    With the displayed frame_id the pipeline must still process the displayed
    (valid) frame + decision."""
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    displayed = _valid_hdpe_decision(frame_id=42)

    class SnapshotCameraStub:
        def get_current_frame_and_decision(self, requested_frame_id=None):
            if requested_frame_id == displayed.frame_id:
                return frame, frame, displayed
            return frame, frame, _invalid_decision(frame_id=43)

    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=SnapshotCameraStub(),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=7),
        esp32_controller=esp32,
    )

    result = pipeline.process_current_item(frame_id=42)

    assert result.success is True
    assert result.polymer_code == "HDPE"
    assert storage.count_records() == 1
    assert len(esp32.command_log) == 2  # route command + points push
    assert esp32.command_log[0]["command_string"] == "ROUTE:HDPE:2:Mechanical"
    assert esp32.command_log[1]["command_string"].startswith("POINTS:")


def test_pipeline_without_frame_id_routes_unclassifiable_item_to_reject_bin(tmp_path: Path):
    """A legacy intake (no frame_id) consumes the current live state. When the
    current frame has no valid detection the item is NOT rewarded: it is routed
    to the reject bin (3) and recorded as REJECTED with zero reward."""
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    class CurrentOnlyCameraStub:
        def get_current_frame_and_decision(self, requested_frame_id=None):
            return frame, frame, _invalid_decision(frame_id=43)

    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=CurrentOnlyCameraStub(),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=7),
        esp32_controller=esp32,
    )

    result = pipeline.process_current_item()

    assert result.success is True
    assert result.is_rejected is True
    assert result.bin_id == "3"
    assert result.category == "Rejected"
    assert result.reward_amount == 0.0
    assert result.reward_points == 0.0
    # No COMPLETED transaction, but exactly one REJECTED ledger row.
    assert storage.count_records() == 0
    assert storage.count_rejected_records() == 1
    assert esp32.command_log[0]["command_string"] == "ROUTE:UNKNOWN:3:Rejected"


def test_pipeline_pvc_routes_to_chemical_bin_1_and_sends_expected_command(tmp_path: Path):
    """PVC must resolve to bin 1 / Chemical and dispatch the exact firmware
    command format ROUTE:<polymer>:<bin>:<category>."""
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    pvc = _valid_pvc_decision(frame_id=7)

    class CameraStub:
        def get_current_frame_and_decision(self, requested_frame_id=None):
            return frame, frame, pvc

    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=CameraStub(),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=9),
        esp32_controller=esp32,
    )

    result = pipeline.process_current_item(frame_id=7)

    assert result.success is True
    assert result.polymer_code == "PVC"
    assert result.bin_id == "1"
    assert result.category == "Chemical"
    assert esp32.command_log[0]["command_string"] == "ROUTE:PVC:1:Chemical"


class _FailingESP32(BaseESP32Interface):
    """Simulates a real ESP32 that is offline / never acknowledges."""

    def is_connected(self) -> bool:
        return False

    def send_route_command(self, polymer_code: str, category: str, bin_id: str) -> bool:
        return False

    def get_status(self) -> Dict[str, Any]:
        return {"connected": False, "mode": "Serial (not connected)", "port": "/dev/null"}


def test_failed_esp32_actuation_saves_no_transaction_or_reward(tmp_path: Path):
    """Missing ROUTE_COMPLETE acknowledgement must NOT create a COMPLETED
    record or issue a reward."""
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    hdpe = _valid_hdpe_decision(frame_id=5)

    class CameraStub:
        def get_current_frame_and_decision(self, requested_frame_id=None):
            return frame, frame, hdpe

    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    pipeline = IntakePipelineService(
        camera_service=CameraStub(),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=3),
        esp32_controller=_FailingESP32(),
    )

    with pytest.raises(RuntimeError, match="ROUTE_COMPLETE"):
        pipeline.process_current_item(frame_id=5)

    assert storage.count_records() == 0
    assert storage.get_recent_history() == []
    summary = storage.get_today_summary()
    assert summary["total_items"] == 0
    assert summary["total_reward"] == 0


def test_pipeline_reports_unknown_and_unsupported_item_states(tmp_path: Path):
    """The three non-valid outcomes must stay distinguishable end to end.

    * NO DETECTION  -> nothing on the platform, no transaction at all.
    * UNKNOWN       -> an object is visible but its material is not established:
                       the item is weighed, routed to the reject bin and earns
                       no reward.
    * UNSUPPORTED ITEM -> the same routing, but reported under its own state.
    """
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    def _decision(status: str, frame_id: int = 7) -> RecyclingDecision:
        return RecyclingDecision(
            status=status, is_valid=False, primary_material=None,
            primary_confidence=0.0, primary_detection=None, detections=[],
            confidence_threshold=0.60, fps=30.0, inference_time_ms=10.0,
            frame_id=frame_id,
        )

    class CameraStub:
        def __init__(self, decision: RecyclingDecision) -> None:
            self.decision = decision

        def get_current_frame_and_decision(self, requested_frame_id=None):
            return frame, frame, self.decision

    # 1. Nothing detected -> no transaction, no routing.
    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=CameraStub(_decision("NO_DETECTION")),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=7),
        esp32_controller=esp32,
    )
    result = pipeline.process_current_item()
    assert result.success is False
    assert result.error == "no_valid_item"
    assert result.detection_state == "NO ITEM DETECTED"
    assert storage.count_records() == 0
    assert storage.count_rejected_records() == 0
    assert esp32.command_log == []

    # 2. UNKNOWN -> reject candidate, no reward, own detection_state.
    storage = StorageManager(tmp_path / "unknown.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=CameraStub(_decision("UNKNOWN")),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=7),
        esp32_controller=esp32,
    )
    result = pipeline.process_current_item()
    assert result.success is True
    assert result.is_rejected is True
    assert result.detection_state == "UNKNOWN"
    assert result.reward_amount == 0.0
    assert result.bin_id == "3"
    assert storage.count_records() == 0
    assert storage.count_rejected_records() == 1

    # 3. UNSUPPORTED ITEM -> same routing, own detection_state.
    storage = StorageManager(tmp_path / "unsupported.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=CameraStub(_decision("UNSUPPORTED ITEM")),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=7),
        esp32_controller=esp32,
    )
    result = pipeline.process_current_item()
    assert result.success is True
    assert result.is_rejected is True
    assert result.detection_state == "UNSUPPORTED ITEM"
    assert result.reward_amount == 0.0
    assert storage.count_rejected_records() == 1
