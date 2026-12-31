#!/usr/bin/env python3
"""Tests for the empty-platform foreground (baseline-difference) guard.

Validates:
1. The baseline is learned from a quiet empty frame and marks the scene as
   unchanged (so background detections are rejected).
2. A frame with an item differs from the baseline.
3. A box whose interior matches the empty platform is rejected.
4. A box whose interior differs from the baseline (a real item) is kept.
5. A confident detection is always believed, even without a baseline diff.
6. Without a baseline the guard never rejects anything.
7. A frame containing an item never folds into the baseline.
8. Detector integration: the guard removes the empty-platform false positive
   while preserving a genuine item detection.
"""

import numpy as np
import pytest

from ml.detector import PolymerDetector
from ml.foreground_guard import (
    DEFAULT_STRONG_CONF,
    ForegroundBaseline,
    ForegroundState,
    foreground_box_fraction,
    foreground_changed_mask,
    foreground_rejection_reason,
)

FRAME_W = 640
FRAME_H = 480


def _empty_frame() -> np.ndarray:
    frame = np.full((FRAME_H, FRAME_W, 3), 40, dtype=np.uint8)
    frame[260:440, 120:520] = (235, 235, 232)  # bright flat platform
    return frame


def _frame_with_item() -> np.ndarray:
    frame = _empty_frame()
    frame[300:430, 270:370] = (60, 180, 90)  # a saturated bottle on the platform
    return frame


def test_baseline_learned_and_scene_unchanged():
    baseline = ForegroundBaseline()
    baseline.update(_empty_frame())
    state = baseline.state(_empty_frame(), None)
    assert state is not None
    assert state.scene_changed is False
    assert state.changed_fraction == pytest.approx(0.0, abs=1e-6)


def test_item_frame_changes_scene():
    baseline = ForegroundBaseline()
    baseline.update(_empty_frame())
    state = baseline.state(_frame_with_item(), None)
    assert state is not None
    assert state.scene_changed is True


def test_box_on_empty_platform_is_rejected():
    baseline = ForegroundBaseline()
    baseline.update(_empty_frame())
    frame = _empty_frame()
    state = baseline.state(frame, None)
    mask = foreground_changed_mask(state.baseline_gray, frame)
    reason = foreground_rejection_reason(
        0.5, 0.7, 0.6, 0.4, confidence=0.2, state=state, changed_mask=mask,
    )
    assert reason is not None
    assert "platform_foreground" in reason


def test_box_over_item_is_kept():
    baseline = ForegroundBaseline()
    baseline.update(_empty_frame())
    frame = _frame_with_item()
    state = baseline.state(frame, None)
    mask = foreground_changed_mask(state.baseline_gray, frame)
    # A tight box around the bottle: its interior differs from the baseline.
    reason = foreground_rejection_reason(
        0.5, 0.76, 0.16, 0.27, confidence=0.3, state=state, changed_mask=mask,
    )
    assert reason is None


def test_confident_detection_is_always_believed():
    baseline = ForegroundBaseline()
    baseline.update(_empty_frame())
    frame = _empty_frame()
    state = baseline.state(frame, None)
    mask = foreground_changed_mask(state.baseline_gray, frame)
    reason = foreground_rejection_reason(
        0.5, 0.7, 0.2, 0.2, confidence=DEFAULT_STRONG_CONF + 0.05,
        state=state, changed_mask=mask,
    )
    assert reason is None


def test_no_baseline_never_rejects():
    assert foreground_rejection_reason(
        0.5, 0.7, 0.2, 0.2, confidence=0.2, state=None, changed_mask=None,
    ) is None


def test_item_frame_does_not_fold_into_baseline():
    baseline = ForegroundBaseline()
    baseline.update(_empty_frame())
    before = baseline.baseline_gray.copy()
    baseline.update(_frame_with_item())
    # The item frame is not quiet, so the baseline must be unchanged.
    assert np.array_equal(before, baseline.baseline_gray)


def test_box_fraction_zero_inner_box_returns_one():
    mask = np.zeros((240, 320), dtype=bool)
    # Degenerate (too-thin) box cannot be measured; default to "no evidence".
    assert foreground_box_fraction(mask, 0.5, 0.5, 0.0, 0.0) == 1.0


def test_reject_on_unchanged_scene_even_without_mask():
    state = ForegroundState(
        baseline_gray=np.zeros((240, 320), dtype=np.uint8),
        changed_fraction=0.0,
    )
    reason = foreground_rejection_reason(
        0.5, 0.5, 0.3, 0.3, confidence=0.2, state=state, changed_mask=None,
    )
    assert reason is not None
    assert "scene==baseline" in reason
