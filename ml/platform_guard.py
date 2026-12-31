#!/usr/bin/env python3
"""Platform (weighing surface) false-positive guard.

The PlasticSense machine has a permanent white weighing platform in the lower
half of the camera view.  YOLO models trained on product photographs have never
seen that surface and can occasionally fire on it, which used to surface as a
"VALID: <polymer>" reading for an empty platform.

This module detects the platform directly in the image - it is a *large, bright,
low-saturation, low-texture* region - and exposes a predicate that rejects a
detection box which swallows that region.  The guard is deliberately
conservative:

* It never rejects a small object sitting **on** the platform (such a box
  covers only a small part of the platform area).
* It never rejects anything when no platform-like region is found.
* It is entirely frame based: no dataset label is involved, so it cannot
  introduce label noise into training.

Every rejection carries a reason string so the live debug log can show exactly
why a detection was dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

# Defaults (overridable by the caller / config).
DEFAULT_MIN_VALUE = 185      # HSV V floor for "white"
DEFAULT_MAX_SATURATION = 55  # HSV S ceiling for "white"
DEFAULT_MIN_REGION_COVERAGE = 0.10   # platform must cover >= 10 % of the frame
DEFAULT_MAX_REGION_COVERAGE = 0.85   # a region filling the frame is background, not a platform
DEFAULT_MAX_TEXTURE = 12.0           # mean |Laplacian| inside the region
# A detection is "the platform itself" only when it swallows most of the
# platform region.  The previous value (0.35) rejected ordinary items resting
# on the platform: a bottle that covers a third of the platform area is still
# an item, not the weighing surface.  At 0.75 a bottle or container on the
# platform survives while the near-whole-platform background box does not.
DEFAULT_MIN_BOX_COVERAGE = 0.75      # box must swallow >= 75 % of the platform region


@dataclass(frozen=True)
class PlatformRegion:
    """A detected bright, flat platform region in the frame."""

    coverage: float
    bbox_norm: Tuple[float, float, float, float]
    mean_value: float
    mean_saturation: float
    texture: float

    def as_dict(self) -> dict:
        return {
            "coverage": round(self.coverage, 4),
            "bbox_norm": [round(v, 4) for v in self.bbox_norm],
            "mean_value": round(self.mean_value, 2),
            "mean_saturation": round(self.mean_saturation, 2),
            "texture": round(self.texture, 3),
        }


def detect_platform_region(
    frame: np.ndarray,
    min_value: int = DEFAULT_MIN_VALUE,
    max_saturation: int = DEFAULT_MAX_SATURATION,
    min_coverage: float = DEFAULT_MIN_REGION_COVERAGE,
    max_coverage: float = DEFAULT_MAX_REGION_COVERAGE,
    max_texture: float = DEFAULT_MAX_TEXTURE,
) -> Optional[PlatformRegion]:
    """Return the platform region of ``frame`` or ``None``.

    ``None`` means "this frame does not show a recognisable platform", in which
    case the guard must not reject anything.
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    height, width = frame.shape[:2]
    if height < 16 or width < 16:
        return None

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2].astype(np.float32)
    saturation = hsv[:, :, 1].astype(np.float32)
    mask = ((value > min_value) & (saturation < max_saturation)).astype(np.uint8)
    # The morphological kernel scales with the frame so that the guard behaves
    # the same way on a 64x64 thumbnail and on a 640x480 camera frame.
    kernel_size = max(3, int(min(height, width) * 0.02))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best_area = 0
    best_label = 0
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            best_label = index
    if best_area == 0:
        return None

    coverage = best_area / float(height * width)
    if not (min_coverage <= coverage <= max_coverage):
        return None

    region_mask = labels == best_label
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    # The texture is measured on the interior of the region: the step at the
    # region border would otherwise dominate the mean on small frames.
    kernel = np.ones((5, 5), np.uint8)
    interior = cv2.erode(region_mask.astype(np.uint8), kernel, iterations=1)
    texture_mask = interior.astype(bool) if interior.any() else region_mask
    texture = float(laplacian[texture_mask].mean())
    if texture > max_texture:
        # A bright but textured region is a busy background, not the flat
        # weighing platform.
        return None

    ys, xs = np.nonzero(region_mask)
    bbox_norm = (
        float(xs.min()) / width,
        float(ys.min()) / height,
        float(xs.max() + 1) / width,
        float(ys.max() + 1) / height,
    )
    return PlatformRegion(
        coverage=coverage,
        bbox_norm=bbox_norm,
        mean_value=float(value[region_mask].mean()),
        mean_saturation=float(saturation[region_mask].mean()),
        texture=texture,
    )


def platform_box_coverage(
    x_center: float,
    y_center: float,
    box_width: float,
    box_height: float,
    region: PlatformRegion,
) -> float:
    """Fraction of the platform region that is covered by the detection box."""
    rx1, ry1, rx2, ry2 = region.bbox_norm
    bx1 = x_center - box_width / 2.0
    by1 = y_center - box_height / 2.0
    bx2 = x_center + box_width / 2.0
    by2 = y_center + box_height / 2.0
    inter_w = max(0.0, min(bx2, rx2) - max(bx1, rx1))
    inter_h = max(0.0, min(by2, ry2) - max(by1, ry1))
    intersection = inter_w * inter_h
    region_area = max(1e-9, (rx2 - rx1) * (ry2 - ry1))
    return intersection / region_area


def platform_rejection_reason(
    x_center: float,
    y_center: float,
    box_width: float,
    box_height: float,
    region: Optional[PlatformRegion],
    min_box_coverage: float = DEFAULT_MIN_BOX_COVERAGE,
) -> Optional[str]:
    """Return a reason string when the box is the platform itself, else None.

    A box is treated as the platform when it swallows (almost) the entire
    detected platform region (``min_box_coverage``, default 0.75).  A plastic
    item resting **on** the platform covers only part of the region and is
    therefore never rejected, even when the item is large.
    """
    if region is None:
        return None
    coverage = platform_box_coverage(x_center, y_center, box_width, box_height, region)
    if coverage >= min_box_coverage:
        return (
            f"platform_surface(box_covers={coverage:.2f} of platform region "
            f">= {min_box_coverage:.2f}; region_coverage={region.coverage:.2f})"
        )
    return None
