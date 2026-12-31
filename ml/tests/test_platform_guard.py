#!/usr/bin/env python3
"""
Tests for the platform false-positive guard and the explicit runtime states.

Validates:
1. Platform region detection on a synthetic platform frame.
2. Platform region NOT detected on a frame without a bright flat surface.
3. A detection box that swallows the platform is rejected.
4. A small object resting on the platform is NOT rejected.
5. Decision engine: candidate detections produce UNKNOWN.
6. Decision engine: an external presence signal produces UNSUPPORTED ITEM.
7. Decision engine: legacy INVALID / UNKNOWN + NO_DETECTION behaviour is intact.
8. Detector integration: the platform guard removes a platform-sized box and
   keeps a small box on the platform.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest

from ml.decision import (
    BoundingBox,
    DecisionEngine,
    Detection,
    RecyclingStatus,
)
from ml.detector import box_passes_filters
from ml.platform_guard import (
    PlatformRegion,
    detect_platform_region,
    platform_box_coverage,
    platform_rejection_reason,
)

FRAME_W = 640
FRAME_H = 480


def _synthetic_platform_frame() -> np.ndarray:
    """A dark room with a bright, flat, low-texture platform in the lower half."""
    frame = np.full((FRAME_H, FRAME_W, 3), 60, dtype=np.uint8)
    # The weighing platform: bright, unsaturated, flat.
    frame[260:440, 120:520] = (238, 238, 235)
    return frame


def _bbox(x_center: float, y_center: float, width: float, height: float) -> BoundingBox:
    return BoundingBox(
        x1=0.0, y1=0.0, x2=1.0, y2=1.0,
        x_center_norm=x_center,
        y_center_norm=y_center,
        width_norm=width,
        height_norm=height,
    )


def test_platform_region_detected_on_platform_frame():
    region = detect_platform_region(_synthetic_platform_frame())
    assert region is not None
    assert region.coverage > 0.20
    assert region.mean_value > 200
    assert region.mean_saturation < 40
    # The platform sits in the lower half of the frame.
    assert region.bbox_norm[1] > 0.45


def test_no_platform_region_without_bright_flat_surface():
    frame = np.full((FRAME_H, FRAME_W, 3), 70, dtype=np.uint8)
    # A textured bright area must not be mistaken for the flat platform.
    rng = np.random.default_rng(7)
    noisy = rng.integers(150, 255, size=(180, 400, 3), dtype=np.uint8)
    frame[260:440, 120:520] = noisy
    assert detect_platform_region(frame) is None


def test_platform_box_is_rejected():
    region = detect_platform_region(_synthetic_platform_frame())
    assert region is not None
    # A box covering the whole platform.
    reason = platform_rejection_reason(0.5, 0.72, 0.62, 0.38, region)
    assert reason is not None
    assert "platform_surface" in reason


def test_small_object_on_platform_is_not_rejected():
    region = detect_platform_region(_synthetic_platform_frame())
    assert region is not None
    # A bottle-sized box sitting in the middle of the platform.
    reason = platform_rejection_reason(0.5, 0.72, 0.10, 0.15, region)
    assert reason is None


def test_large_bottle_on_platform_is_not_rejected():
    """Regression: a real item overlaps the platform and must still survive.

    This box covers ~38 % of the platform region.  The previous 0.35 default
    rejected it, which is why detection "disappeared" after the platform guard
    was introduced.
    """
    region = detect_platform_region(_synthetic_platform_frame())
    assert region is not None
    reason = platform_rejection_reason(0.5, 0.72, 0.30, 0.30, region)
    assert reason is None


def test_near_whole_platform_box_is_rejected():
    region = detect_platform_region(_synthetic_platform_frame())
    assert region is not None
    # The classic empty-platform false positive: the box is the platform.
    reason = platform_rejection_reason(0.50, 0.73, 0.60, 0.35, region)
    assert reason is not None
    assert "platform_surface" in reason


def test_box_wrapping_platform_plus_margin_is_still_rejected():
    region = detect_platform_region(_synthetic_platform_frame())
    assert region is not None
    # A background box that contains the platform and extends past it.
    reason = platform_rejection_reason(0.5, 0.72, 0.90, 0.90, region)
    assert reason is not None
    assert "platform_surface" in reason


def test_default_platform_coverage_only_rejects_the_surface_itself():
    from ml.platform_guard import DEFAULT_MIN_BOX_COVERAGE

    assert DEFAULT_MIN_BOX_COVERAGE >= 0.75


def test_live_config_default_keeps_items_on_the_platform():
    from plasticsense.config import LIVE_PLATFORM_MIN_BOX_COVERAGE

    assert LIVE_PLATFORM_MIN_BOX_COVERAGE >= 0.75


def test_restored_live_defaults_do_not_filter_boxes():
    """Rollback 2026-10-22: match the 2026-10-21 known-good live pipeline.

    Yesterday's backup had ROI=None, min_box_area=0.0 and no platform guard.
    The 2026-10-22 filters made real items disappear, so they are opt-in again.
    """
    from plasticsense.config import (
        LIVE_CAMERA_ROI,
        LIVE_DETECT_CANDIDATES,
        LIVE_MAX_BOX_AREA,
        LIVE_MIN_BOX_AREA,
        LIVE_MIN_ROI_OVERLAP,
        LIVE_PLATFORM_GUARD,
    )

    assert LIVE_CAMERA_ROI is None
    assert LIVE_MIN_BOX_AREA == 0.0
    assert LIVE_MAX_BOX_AREA == 1.0
    assert LIVE_MIN_ROI_OVERLAP == 0.0
    assert LIVE_PLATFORM_GUARD is False
    assert LIVE_DETECT_CANDIDATES is False
    # Consequence (yesterday's behaviour): a large box is no longer geometric-
    # ally rejected; only the confidence threshold still applies.
    assert box_passes_filters(
        0.50, 0.63, 0.97, 0.73,
        roi=LIVE_CAMERA_ROI,
        min_box_area=LIVE_MIN_BOX_AREA,
        max_box_area=LIVE_MAX_BOX_AREA,
        min_roi_overlap=LIVE_MIN_ROI_OVERLAP,
    )


def test_foreground_guard_is_opt_in_by_default():
    from plasticsense.config import (
        LIVE_FOREGROUND_GUARD,
        LIVE_FOREGROUND_MIN_BOX_FRACTION,
        LIVE_FOREGROUND_STRONG_CONF,
    )

    assert LIVE_FOREGROUND_GUARD is False
    assert LIVE_FOREGROUND_MIN_BOX_FRACTION == pytest.approx(0.04)
    assert LIVE_FOREGROUND_STRONG_CONF == pytest.approx(0.60)


def test_platform_box_coverage_math():
    region = PlatformRegion(
        coverage=0.4,
        bbox_norm=(0.2, 0.5, 0.8, 0.9),
        mean_value=235.0,
        mean_saturation=5.0,
        texture=1.0,
    )
    # Full overlap.
    assert platform_box_coverage(0.5, 0.7, 0.6, 0.4, region) == pytest.approx(1.0)
    # Half overlap.
    assert platform_box_coverage(0.2, 0.7, 0.6, 0.4, region) == pytest.approx(0.5)
    # No overlap.
    assert platform_box_coverage(0.05, 0.1, 0.1, 0.1, region) == pytest.approx(0.0)


def test_platform_guard_absent_region_never_rejects():
    assert platform_rejection_reason(0.5, 0.7, 0.9, 0.9, None) is None


def test_decision_engine_candidate_detections_produce_unknown():
    engine = DecisionEngine(default_conf_threshold=0.60)
    candidate = Detection(
        class_id=0,
        class_name="PET",
        confidence=0.30,
        bbox=_bbox(0.5, 0.7, 0.1, 0.15),
    )
    decision = engine.evaluate(
        raw_detections=[],
        candidate_detections=[candidate],
    )
    assert decision.status == RecyclingStatus.UNKNOWN.value
    assert decision.is_valid is False
    assert decision.primary_material is None
    assert decision.route_bin_id == "3"


def test_decision_engine_presence_signal_produces_unsupported_item():
    engine = DecisionEngine(default_conf_threshold=0.60)
    decision = engine.evaluate(raw_detections=[], item_present=True)
    assert decision.status == RecyclingStatus.UNSUPPORTED_ITEM.value
    assert decision.is_valid is False
    assert decision.route_bin_id == "3"


def test_decision_engine_legacy_behaviour_unchanged():
    engine = DecisionEngine(default_conf_threshold=0.60)

    empty = engine.evaluate(raw_detections=[])
    assert empty.status == RecyclingStatus.NO_DETECTION.value

    below = engine.evaluate(raw_detections=[Detection(
        class_id=0, class_name="PET", confidence=0.45, bbox=_bbox(0.5, 0.7, 0.1, 0.15),
    )])
    assert below.status == RecyclingStatus.INVALID_UNKNOWN.value

    valid = engine.evaluate(raw_detections=[Detection(
        class_id=0, class_name="PET", confidence=0.88, bbox=_bbox(0.5, 0.7, 0.1, 0.15),
    )])
    assert valid.status == RecyclingStatus.VALID.value
    assert valid.primary_material == "PET"


def test_decision_engine_valid_detection_wins_over_candidate():
    engine = DecisionEngine(default_conf_threshold=0.60)
    decision = engine.evaluate(
        raw_detections=[Detection(
            class_id=1, class_name="HDPE", confidence=0.81, bbox=_bbox(0.5, 0.7, 0.1, 0.15),
        )],
        candidate_detections=[Detection(
            class_id=0, class_name="PET", confidence=0.22, bbox=_bbox(0.2, 0.6, 0.1, 0.15),
        )],
    )
    assert decision.status == RecyclingStatus.VALID.value
    assert decision.primary_material == "HDPE"
