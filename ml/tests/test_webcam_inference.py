#!/usr/bin/env python3
"""
Unit and Integration Tests for Real-Time Webcam Inference and Decision Engine.

Validates:
1. Polymer taxonomy metadata and 6-class registry.
2. BoundingBox computations and serialization.
3. DecisionEngine status evaluation (VALID vs INVALID / UNKNOWN).
4. Multi-object detection ranking and primary material resolution.
5. Dynamic confidence threshold adaptation.
6. Modular callback and hardware hook dispatching.
7. PolymerDetector initialization, CUDA/CPU inference, and HUD overlay rendering.
8. WebcamInferenceApp headless session lifecycle and resource cleanup.
"""

import time
from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import torch

from ml.decision import (
    POLYMER_BY_CODE,
    POLYMER_REGISTRY,
    BoundingBox,
    DecisionEngine,
    Detection,
    PolymerMetadata,
    RecyclingDecision,
    RecyclingStatus,
)
from ml.detector import PolymerDetector
from ml.scripts.webcam_inference import WebcamInferenceApp, resolve_model_weights

WEIGHTS_PATH = Path("ml/runs/yolo11s_polymer_60ep/weights/best.pt")


@pytest.fixture
def mock_bbox() -> BoundingBox:
    return BoundingBox(
        x1=100.0,
        y1=100.0,
        x2=300.0,
        y2=400.0,
        x_center_norm=0.3125,
        y_center_norm=0.3906,
        width_norm=0.3125,
        height_norm=0.4688,
    )


def test_polymer_taxonomy_registry():
    """Verifies standard 6-class resin identification codes (PET, HDPE, PVC, LDPE, PP, PS)."""
    assert len(POLYMER_REGISTRY) == 6
    expected_codes = ["PET", "HDPE", "PVC", "LDPE", "PP", "PS"]

    # The machine has three physical bins: 1 = chemical, 2 = mechanical.
    expected_bins = {"PET": "2", "HDPE": "2", "PP": "2",
                     "PVC": "1", "LDPE": "1", "PS": "1"}

    for idx, code in enumerate(expected_codes):
        assert idx in POLYMER_REGISTRY
        meta = POLYMER_REGISTRY[idx]
        assert meta.code == code
        assert meta.resin_id == (idx + 1)
        assert meta.default_bin_id == expected_bins[code]
        assert len(meta.bgr_color) == 3
        assert code in POLYMER_BY_CODE


def test_bounding_box_properties(mock_bbox: BoundingBox):
    """Verifies bounding box dimension calculations."""
    assert mock_bbox.width == 200.0
    assert mock_bbox.height == 300.0
    assert mock_bbox.area == 60000.0
    assert mock_bbox.to_int_xyxy() == (100, 100, 300, 400)


def test_decision_engine_empty_detections():
    """With no candidate detections at all, the frame is NO_DETECTION (an
    empty platform) rather than an unclassifiable item."""
    engine = DecisionEngine(default_conf_threshold=0.60)
    decision = engine.evaluate(raw_detections=[], fps=30.0, inference_time_ms=12.5)

    assert decision.status == RecyclingStatus.NO_DETECTION.value
    assert decision.is_valid is False
    assert decision.primary_material is None
    assert decision.primary_confidence == 0.0
    assert decision.primary_detection is None
    assert decision.total_detections == 0
    assert decision.route_bin_id == "3"


def test_decision_engine_below_threshold(mock_bbox: BoundingBox):
    """When detections are below confidence threshold, status is INVALID / UNKNOWN."""
    engine = DecisionEngine(default_conf_threshold=0.60)
    raw = [
        Detection(
            class_id=0,
            class_name="PET",
            confidence=0.45,  # Below 0.60 threshold
            bbox=mock_bbox,
        )
    ]
    decision = engine.evaluate(raw_detections=raw)

    assert decision.status == RecyclingStatus.INVALID_UNKNOWN.value
    assert decision.is_valid is False
    assert decision.primary_material is None
    assert decision.total_detections == 0


def test_decision_engine_single_valid_detection(mock_bbox: BoundingBox):
    """When a recognized polymer is detected >= threshold, status is VALID."""
    engine = DecisionEngine(default_conf_threshold=0.60)
    raw = [
        Detection(
            class_id=0,
            class_name="PET",
            confidence=0.88,
            bbox=mock_bbox,
        )
    ]
    decision = engine.evaluate(raw_detections=raw, fps=45.0, inference_time_ms=10.0)

    assert decision.status == RecyclingStatus.VALID.value
    assert decision.is_valid is True
    assert decision.primary_material == "PET"
    assert decision.primary_confidence == 0.88
    assert decision.primary_detection is not None
    assert decision.primary_detection.is_primary is True
    assert decision.total_detections == 1
    assert decision.route_bin_id == "2"
    assert decision.esp32_command == "ROUTE:PET:2:Mechanical"
    # Points depend on the measured weight and are awarded by the reward
    # engine at 1 point per rupee — a detection alone cannot know them.
    assert decision.reward_points is None


def test_decision_engine_multi_object_primary_material_selection(mock_bbox: BoundingBox):
    """
    When multiple objects are detected, all detections are retained
    and the highest-confidence detection is identified as the primary material.
    """
    engine = DecisionEngine(default_conf_threshold=0.60)
    raw = [
        Detection(
            class_id=1,
            class_name="HDPE",
            confidence=0.72,
            bbox=mock_bbox,
        ),
        Detection(
            class_id=0,
            class_name="PET",
            confidence=0.94,  # Highest confidence
            bbox=mock_bbox,
        ),
        Detection(
            class_id=4,
            class_name="PP",
            confidence=0.65,
            bbox=mock_bbox,
        ),
    ]

    decision = engine.evaluate(raw_detections=raw)

    assert decision.status == RecyclingStatus.VALID.value
    assert decision.is_valid is True
    assert decision.total_detections == 3
    assert decision.class_counts == {"PET": 1, "HDPE": 1, "PP": 1}

    # Primary should be PET (0.94)
    assert decision.primary_material == "PET"
    assert decision.primary_confidence == 0.94
    assert decision.primary_detection.is_primary is True

    # Secondary objects must NOT be primary
    assert decision.detections[1].class_name == "HDPE"
    assert decision.detections[1].is_primary is False
    assert decision.detections[2].class_name == "PP"
    assert decision.detections[2].is_primary is False


def test_decision_engine_dynamic_threshold(mock_bbox: BoundingBox):
    """Verifies that changing threshold dynamically affects subsequent evaluations."""
    engine = DecisionEngine(default_conf_threshold=0.60)
    raw = [
        Detection(
            class_id=3,
            class_name="LDPE",
            confidence=0.68,
            bbox=mock_bbox,
        )
    ]

    # At 0.60 -> VALID
    dec1 = engine.evaluate(raw_detections=raw)
    assert dec1.status == RecyclingStatus.VALID.value

    # Increase to 0.75 -> INVALID
    engine.set_confidence_threshold(0.75)
    dec2 = engine.evaluate(raw_detections=raw)
    assert dec2.status == RecyclingStatus.INVALID_UNKNOWN.value


def test_decision_engine_callbacks_and_hardware_hooks(mock_bbox: BoundingBox):
    """Verifies callback and hardware hook dispatching for future ESP32 / load cell integration."""
    engine = DecisionEngine(default_conf_threshold=0.50)
    callback_events: List[RecyclingDecision] = []

    def on_decision(dec: RecyclingDecision):
        callback_events.append(dec)

    def load_cell_hook(dec: RecyclingDecision):
        return {"measured_weight_grams": 42.5, "esp32_status": "READY"}

    engine.register_callback(on_decision)
    engine.register_hardware_hook(load_cell_hook)

    raw = [
        Detection(
            class_id=0,
            class_name="PET",
            confidence=0.85,
            bbox=mock_bbox,
        )
    ]

    dec = engine.evaluate(raw_detections=raw)

    assert len(callback_events) == 1
    assert callback_events[0].primary_material == "PET"
    assert dec.extra_metadata.get("measured_weight_grams") == 42.5
    assert dec.extra_metadata.get("esp32_status") == "READY"


@pytest.mark.skipif(not WEIGHTS_PATH.exists(), reason="YOLO11s weights not found")
def test_polymer_detector_model_loading_and_inference():
    """Tests loading the finalized YOLO11s model and running dummy inference."""
    detector = PolymerDetector(
        weights_path=WEIGHTS_PATH,
        conf_threshold=0.60,
    )

    assert len(detector.class_names) == 6
    assert detector.class_names[0] == "PET"

    # Inference on blank frame
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    decision = detector.predict_frame(dummy_frame, fps=30.0)

    assert isinstance(decision, RecyclingDecision)
    assert decision.status in (
        RecyclingStatus.VALID.value,
        RecyclingStatus.INVALID_UNKNOWN.value,
        RecyclingStatus.NO_DETECTION.value,
    )

    # Frame annotation
    annotated = detector.annotate_frame(dummy_frame, decision, show_hud=True, show_controls=True)
    assert annotated.shape == dummy_frame.shape
    assert annotated.dtype == np.uint8


@pytest.mark.skipif(not WEIGHTS_PATH.exists(), reason="YOLO11s weights not found")
def test_polymer_detector_cuda_or_cpu_execution():
    """Verifies detector runs successfully on CUDA (if available) or CPU fallback."""
    expected_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = PolymerDetector(
        weights_path=WEIGHTS_PATH,
        device=expected_dev,
    )
    assert detector.device == expected_dev

    dummy_frame = np.ones((640, 640, 3), dtype=np.uint8) * 128
    decision = detector.predict_frame(dummy_frame)
    assert decision is not None
    assert decision.inference_time_ms >= 0.0


@pytest.mark.skipif(not WEIGHTS_PATH.exists(), reason="YOLO11s weights not found")
def test_webcam_app_lifecycle_headless():
    """Verifies WebcamInferenceApp initializes, processes frames headless, and exits cleanly."""
    app = WebcamInferenceApp(
        weights_path=WEIGHTS_PATH,
        source=0,
        conf_threshold=0.60,
        headless=True,
        max_frames=2,
    )

    app.run()
    assert app.frame_count <= 2
    assert app.cap is None  # Cap must be released during cleanup
