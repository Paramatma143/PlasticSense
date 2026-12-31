"""Regression coverage for the empty-platform false-detection fix.

The permanent white weighing platform produced a single full-frame PVC
detection (``conf=0.7066``, box ~98% x 100% of the frame) on an empty scale.
These tests lock the layered guards that keep that frame from ever creating a
transaction:

    * live ROI / max-area / ROI-overlap geometry filters,
    * NO_DETECTION (empty platform) vs INVALID/UNKNOWN (unclassifiable item),
    * staged-item TTL and re-validation,
    * refusing an unknown/expired frame_id instead of substituting the live frame.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

from ml.decision import (
    BoundingBox,
    DecisionEngine,
    Detection,
    RecyclingDecision,
    RecyclingStatus,
)
from ml.detector import box_passes_filters
from plasticsense.config import (
    LIVE_MAX_BOX_AREA,
    LIVE_MIN_BOX_AREA,
    LIVE_MIN_ROI_OVERLAP,
)
from plasticsense.hardware.esp32_interface import MockESP32Controller
from plasticsense.hardware.weight_provider import MockWeightProvider
from plasticsense.services.camera import CameraStreamService
from plasticsense.services.ir_intake import (
    SESSION_IDLE,
    SESSION_STAGED,
    IrIntakeSessionWorker,
    StagedItem,
)
from plasticsense.services.pipeline import IntakePipelineService
from plasticsense.storage.db import StorageManager

FRAME = np.zeros((32, 32, 3), dtype=np.uint8)

# Exact live evidence from the empty platform: normalized xywh.
PLATFORM_BOX = dict(cx=0.4997, cy=0.4998, w=0.9789, h=0.9995)


def _detection(name="HDPE", conf=0.9, cx=0.55, cy=0.42, w=0.2, h=0.2, class_id=1):
    return Detection(
        class_id=class_id,
        class_name=name,
        confidence=conf,
        bbox=BoundingBox(
            x1=0, y1=0, x2=10, y2=10,
            x_center_norm=cx, y_center_norm=cy,
            width_norm=w, height_norm=h,
        ),
        is_primary=True,
    )


def _decision(detection, frame_id=1, status=None, valid=None):
    if detection is None:
        valid = False if valid is None else valid
        return RecyclingDecision(
            status=status or RecyclingStatus.NO_DETECTION.value,
            is_valid=valid,
            primary_material=None,
            primary_confidence=0.0,
            primary_detection=None,
            detections=[],
            confidence_threshold=0.35,
            fps=30.0,
            inference_time_ms=5.0,
            frame_id=frame_id,
        )
    return RecyclingDecision(
        status=status or RecyclingStatus.VALID.value,
        is_valid=True if valid is None else valid,
        primary_material=detection.class_name if valid is not False else None,
        primary_confidence=detection.confidence,
        primary_detection=detection,
        detections=[detection],
        confidence_threshold=0.35,
        fps=30.0,
        inference_time_ms=5.0,
        frame_id=frame_id,
    )


def _pipeline(tmp_path: Path, camera_service, weight_grams=42.5):
    class _Weight:
        def __init__(self, grams):
            self.grams = grams

        def get_weight(self, detected_polymer=None):
            from plasticsense.hardware.base import WeightReading
            return WeightReading(
                weight_grams=self.grams,
                weight_kg=self.grams / 1000.0,
                is_mock=False,
                sensor_connected=True,
                unit="g",
                timestamp=time.time(),
            )

        def is_connected(self):
            return True

    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=camera_service,
        storage_manager=storage,
        weight_provider=_Weight(weight_grams),
        esp32_controller=esp32,
    )
    return pipeline, storage, esp32


class _CameraStub:
    def __init__(self, decision, is_sample_mode=False):
        self.decision = decision
        self.is_sample_mode = is_sample_mode
        self.roi = (0.30, 0.15, 0.88, 0.68)
        self.min_box_area = LIVE_MIN_BOX_AREA
        self.max_box_area = LIVE_MAX_BOX_AREA
        self.min_roi_overlap = LIVE_MIN_ROI_OVERLAP

    def get_current_frame_and_decision(self, requested_frame_id=None):
        if requested_frame_id is not None and requested_frame_id != self.decision.frame_id:
            return None, None, None
        return FRAME, FRAME, self.decision


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def test_guard_filters_reject_the_observed_empty_platform_box():
    """The opt-in guard stack still rejects the observed platform box."""
    assert not box_passes_filters(
        PLATFORM_BOX["cx"], PLATFORM_BOX["cy"],
        PLATFORM_BOX["w"], PLATFORM_BOX["h"],
        roi=(0.30, 0.15, 0.88, 0.68),
        min_box_area=0.002,
        max_box_area=0.50,
        min_roi_overlap=0.60,
    )


def test_guard_filters_accept_a_normally_placed_item():
    assert box_passes_filters(
        0.55, 0.42, 0.20, 0.20,
        roi=(0.30, 0.15, 0.88, 0.68),
        min_box_area=0.002,
        max_box_area=0.50,
        min_roi_overlap=0.60,
    )


def test_decision_engine_distinguishes_empty_platform_from_unclassifiable_object():
    engine = DecisionEngine(default_conf_threshold=0.35)
    empty = engine.evaluate(raw_detections=[])
    assert empty.status == RecyclingStatus.NO_DETECTION.value

    # An unsupported/low-confidence object still counts as a candidate so the
    # operator-confirmed reject path can require a proven weight.
    candidate = engine.evaluate(raw_detections=[
        Detection(class_id=9, class_name="Glass", confidence=0.9,
                  bbox=BoundingBox(0, 0, 10, 10)),
    ])
    assert candidate.status == RecyclingStatus.INVALID_UNKNOWN.value


# ---------------------------------------------------------------------------
# Pipeline transactions
# ---------------------------------------------------------------------------
def test_empty_platform_no_detection_creates_no_transaction(tmp_path: Path):
    camera = _CameraStub(_decision(None, frame_id=5))
    pipeline, storage, esp32 = _pipeline(tmp_path, camera, weight_grams=42.5)

    result = pipeline.process_current_item(frame_id=5)

    assert result.success is False
    assert result.error == "no_valid_item"
    assert result.transaction_id is None
    assert storage.count_records() == 0
    assert storage.count_rejected_records() == 0
    assert esp32.command_log == []


def test_unclassifiable_object_with_a_real_load_still_reaches_the_reject_bin(tmp_path: Path):
    decision = _decision(
        _detection(name="Glass", conf=0.9),
        frame_id=6,
        status=RecyclingStatus.INVALID_UNKNOWN.value,
        valid=False,
    )
    camera = _CameraStub(decision)
    pipeline, storage, esp32 = _pipeline(tmp_path, camera, weight_grams=42.5)

    result = pipeline.process_current_item(frame_id=6)

    assert result.success is True
    assert result.is_rejected is True
    assert result.bin_id == "3"
    assert storage.count_records() == 0
    assert storage.count_rejected_records() == 1
    assert esp32.command_log[0]["command_string"] == "ROUTE:UNKNOWN:3:Rejected"


def test_platform_sized_staged_detection_is_refused_without_a_transaction(tmp_path: Path):
    det = _detection(name="PVC", conf=0.7066, **PLATFORM_BOX)
    staged = StagedItem(
        session_id="IRS-STALE01",
        frame_id=9,
        material="PVC",
        confidence=0.7066,
        decision=_decision(det, frame_id=9),
        raw_frame=FRAME,
        annotated_frame=FRAME,
        staged_at=time.time(),
    )
    camera = _CameraStub(staged.decision)
    pipeline, storage, esp32 = _pipeline(tmp_path, camera)

    result = pipeline.process_current_item(staged=staged)

    assert result.success is False
    assert result.error == "no_valid_item"
    assert storage.count_records() == 0
    assert storage.count_rejected_records() == 0
    assert esp32.command_log == []


def test_expired_staged_item_is_refused_before_routing(tmp_path: Path):
    det = _detection(name="HDPE", conf=0.9)
    staged = StagedItem(
        session_id="IRS-OLD0001",
        frame_id=10,
        material="HDPE",
        confidence=0.9,
        decision=_decision(det, frame_id=10),
        raw_frame=FRAME,
        annotated_frame=FRAME,
        staged_at=time.time() - 600.0,
    )
    camera = _CameraStub(staged.decision)
    pipeline, storage, esp32 = _pipeline(tmp_path, camera)

    result = pipeline.process_current_item(staged=staged)

    assert result.success is False
    assert storage.count_records() == 0
    assert esp32.command_log == []


def test_unknown_frame_id_is_refused_not_substituted(tmp_path: Path):
    decision = _decision(_detection(name="HDPE", conf=0.9), frame_id=3)
    camera = _CameraStub(decision)
    pipeline, storage, esp32 = _pipeline(tmp_path, camera)

    result = pipeline.process_current_item(frame_id=999)

    assert result.success is False
    assert storage.count_records() == 0
    assert esp32.command_log == []


# ---------------------------------------------------------------------------
# Staged-item TTL
# ---------------------------------------------------------------------------
def _worker(staged_age_s: float, ttl_s: float = 60.0) -> IrIntakeSessionWorker:
    worker = object.__new__(IrIntakeSessionWorker)
    worker._state_lock = threading.RLock()
    worker.staged_ttl_s = ttl_s
    worker._session_state = SESSION_STAGED
    worker._session_id = "IRS-TTL0001"
    worker._pending = StagedItem(
        session_id="IRS-TTL0001",
        frame_id=77,
        material="PVC",
        confidence=0.71,
        decision=_decision(None, frame_id=77),
        staged_at=time.time() - staged_age_s,
    )
    worker._object_present = True
    worker._sessions_started = 1
    worker._triggers_ignored = 0
    worker._staged_items = 1
    return worker


def test_fresh_staged_item_is_returned():
    worker = _worker(staged_age_s=5.0)
    assert worker.get_pending_item() is not None


def test_stale_staged_item_expires_and_cannot_be_confirmed():
    worker = _worker(staged_age_s=600.0)
    assert worker.get_pending_item() is None
    assert worker.get_pending("IRS-TTL0001") is None
    assert worker.get_state()["pending"] is None
    assert worker.get_state()["session_state"] == SESSION_IDLE
