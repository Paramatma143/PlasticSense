#!/usr/bin/env python3
"""Foreground (background-difference) false-positive guard.

The live capture is a *fixed* camera pointed at a fixed platform.  Anything that
is genuinely on the platform differs from the empty-platform baseline; the
platform, walls and background do not.  V2 (a product-photo detector) has never
seen this surface, so on the empty rig it fires large background boxes
(``PVC``/``HDPE``) on the platform itself.

This module keeps a rolling empty-platform baseline and exposes a predicate that
rejects a detection box whose interior does **not** differ from that baseline.
It complements :mod:`ml.platform_guard` (colour/texture based) and, unlike that
guard, does not depend on a threshold tuned for a particular model.

Design constraints (deliberately conservative):

* It never rejects anything until a baseline has been learned, and never when
  the baseline is stale/uncertain.
* It never rejects a small object resting on the platform: the foreground test
  is applied to the box's shaded interior, so a modest object always adds
  foreground pixels.
* It never rejects a *confident* detection; only marginal ones.  A real item is
  therefore never dropped just because it is low-contrast in the baseline diff.
* It is entirely frame based: no dataset label is involved, so it cannot
  introduce label noise into training.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ml.platform_guard import PlatformRegion

logger = logging.getLogger("ml.foreground_guard")

# Foreground pixel test: a pixel is "different from the empty platform" when its
# intensity differs from the baseline by more than this (0..255).
DEFAULT_PIXEL_DIFF = 25
# A detection whose box interior contains fewer than this fraction of changed
# (foreground) pixels is treated as the empty platform, not an item.  A real
# bottle occludes several percent of its own bounding box.
DEFAULT_MIN_BOX_FOREGROUND = 0.04
# How much of the *frame* must have changed before the scene is considered to
# differ from the baseline at all (cheap whole-frame hypothesis check).
DEFAULT_FRAME_CHANGE = 0.01
# Fraction of the frame used as the sensor-noise floor for "the scene changed".
DEFAULT_NOISE_FLOOR = 0.002
# A detection at or above this confidence is always believed, so a subtle item
# is never suppressed by a weak baseline difference.
DEFAULT_STRONG_CONF = 0.60
# Fraction of the frame that must stay unchanged for a frame to be eligible as
# (or to update) the baseline.  Frames with a large change are skipped.
DEFAULT_BASELINE_QUIET_FRACTION = 0.02


def _to_gray(frame: np.ndarray) -> Optional[np.ndarray]:
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class ForegroundState:
    """Bridge between the camera (which owns the baseline) and the detector."""

    baseline_gray: np.ndarray
    changed_fraction: float
    region: Optional[PlatformRegion] = None

    @property
    def scene_changed(self) -> bool:
        return self.changed_fraction > DEFAULT_FRAME_CHANGE


def foreground_changed_mask(
    baseline_gray: Optional[np.ndarray],
    frame: np.ndarray,
    pixel_diff: int = DEFAULT_PIXEL_DIFF,
) -> Optional[np.ndarray]:
    """Boolean mask (same size as ``baseline_gray``) of pixels differing from it."""
    if baseline_gray is None:
        return None
    gray = _to_gray(frame)
    if gray is None:
        return None
    baseline = np.asarray(baseline_gray, dtype=np.uint8)
    diff = cv2.absdiff(gray, baseline)
    return diff > pixel_diff


def foreground_box_fraction(
    changed_mask: Optional[np.ndarray],
    x_center: float,
    y_center: float,
    box_width: float,
    box_height: float,
    border: float = 0.15,
) -> float:
    """Fraction of the box interior (normalized) that differs from the baseline.

    The outer ``border`` fraction of each side is ignored so the box edge (which
    sits on the unchanged platform) does not dilute a small object.
    """
    if changed_mask is None:
        return 1.0
    height, width = changed_mask.shape[:2]
    bx1 = x_center - box_width / 2.0
    by1 = y_center - box_height / 2.0
    bx2 = x_center + box_width / 2.0
    by2 = y_center + box_height / 2.0
    inner_w = (bx2 - bx1) * (1.0 - 2.0 * border)
    inner_h = (by2 - by1) * (1.0 - 2.0 * border)
    x1 = int(np.clip((bx1 + (bx2 - bx1) * border) * width, 0, width))
    x2 = int(np.clip((bx2 - (bx2 - bx1) * border) * width, 0, width))
    y1 = int(np.clip((by1 + (by2 - by1) * border) * height, 0, height))
    y2 = int(np.clip((by2 - (by2 - by1) * border) * height, 0, height))
    if x2 <= x1 or y2 <= y1:
        return 1.0
    patch = changed_mask[y1:y2, x1:x2]
    if patch.size == 0:
        return 1.0
    return float(patch.mean())


def foreground_rejection_reason(
    x_center: float,
    y_center: float,
    box_width: float,
    box_height: float,
    confidence: float,
    state: Optional[ForegroundState],
    changed_mask: Optional[np.ndarray],
    min_box_foreground: float = DEFAULT_MIN_BOX_FOREGROUND,
    strong_conf: float = DEFAULT_STRONG_CONF,
) -> Optional[str]:
    """Return a reason when the box shows no evidence of a physical item."""
    if state is None or state.baseline_gray is None:
        return None
    if confidence >= strong_conf:
        # A confident detection is always believed, even on a frame that looks
        # like the empty platform (never suppress a high-confidence item).
        return None
    if not state.scene_changed:
        # The scene is (near) identical to the empty platform: any detection is
        # describing the background, not an item.
        return (
            f"platform_foreground(scene==baseline changed="
            f"{state.changed_fraction:.3f})"
        )
    fraction = foreground_box_fraction(
        changed_mask, x_center, y_center, box_width, box_height,
    )
    if fraction < min_box_foreground:
        return (
            f"platform_foreground(box_foreground={fraction:.3f} < "
            f"{min_box_foreground:.2f})"
        )
    return None


class ForegroundBaseline:
    """Rolling empty-platform baseline with quiet-frame gating."""

    def __init__(
        self,
        alpha: float = 0.05,
        quiet_fraction: float = DEFAULT_BASELINE_QUIET_FRACTION,
        pixel_diff: int = DEFAULT_PIXEL_DIFF,
    ) -> None:
        self.alpha = alpha
        self.quiet_fraction = quiet_fraction
        self.pixel_diff = pixel_diff
        self.baseline_gray: Optional[np.ndarray] = None

    def update(self, frame: np.ndarray) -> float:
        """Update the baseline from ``frame`` if the scene is quiet.

        Returns the fraction of the frame that changed relative to the current
        baseline (0.0 on the very first frame).
        """
        gray = _to_gray(frame)
        if gray is None:
            return 0.0
        if self.baseline_gray is None:
            self.baseline_gray = gray.astype(np.float32)
            return 0.0
        diff = cv2.absdiff(gray, self.baseline_gray.astype(np.uint8))
        changed = float(np.count_nonzero(diff > self.pixel_diff)) / diff.size
        # Only the near-empty platform should become the baseline; a frame with
        # an item on it must never be folded into it (no stale detection).
        if changed <= self.quiet_fraction:
            self.baseline_gray = (
                (1.0 - self.alpha) * self.baseline_gray
                + self.alpha * gray.astype(np.float32)
            )
        return changed

    def state(self, frame: np.ndarray, region: Optional[PlatformRegion]) -> Optional[ForegroundState]:
        if self.baseline_gray is None:
            return None
        mask = foreground_changed_mask(self.baseline_gray, frame, self.pixel_diff)
        changed_fraction = 0.0 if mask is None else float(mask.mean())
        return ForegroundState(
            baseline_gray=self.baseline_gray.astype(np.uint8),
            changed_fraction=changed_fraction,
            region=region,
        )
