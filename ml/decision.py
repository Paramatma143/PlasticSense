#!/usr/bin/env python3
"""
AI Recycling Decision Engine & Domain Models.

Provides modular data structures, polymer classification metadata, detection
parsing, validation status logic (VALID vs INVALID / UNKNOWN), primary material
resolution, and event hooks for future hardware (load cell, ESP32, routing logic).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("recycling_decision")


class RecyclingStatus(str, Enum):
    """System decision status classification."""
    VALID = "VALID"
    INVALID_UNKNOWN = "INVALID / UNKNOWN"
    # Explicit live-camera states (Phase E). Additive; the detection engine still
    # emits INVALID_UNKNOWN for a normal no-detection frame.
    NO_DETECTION = "NO_DETECTION"
    CONFIRMING = "CONFIRMING"
    CAMERA_UNAVAILABLE = "CAMERA_UNAVAILABLE"
    # Explicit operator-facing states (V4). These separate the three cases the
    # machine must never confuse with each other:
    #   NO_ITEM_DETECTED  - nothing is on the platform (no reward, no routing)
    #   UNKNOWN           - something IS on the platform but its material could
    #                       not be established (reject candidate)
    #   UNSUPPORTED_ITEM  - a load was proven on the scale, but the item is not
    #                       one of the six supported polymers (reject candidate)
    NO_ITEM_DETECTED = "NO ITEM DETECTED"
    UNKNOWN = "UNKNOWN"
    UNSUPPORTED_ITEM = "UNSUPPORTED ITEM"


@dataclass(frozen=True)
class PolymerMetadata:
    """Information and properties for a plastic polymer class."""
    class_id: int
    code: str
    name: str
    resin_id: int
    bgr_color: Tuple[int, int, int]
    hex_color: str
    description: str
    default_bin_id: str
    recyclable: bool = True
    category: str = "Mechanical"


# Standard 6-class Plastic Polymer Taxonomy (Resin Identification Codes 1-6)
POLYMER_REGISTRY: Dict[int, PolymerMetadata] = {
    0: PolymerMetadata(
        class_id=0,
        code="PET",
        name="Polyethylene Terephthalate",
        resin_id=1,
        bgr_color=(235, 140, 20),  # Sky Blue / Cyan
        hex_color="#148CEB",
        description="Clear beverage bottles, soda containers, food trays",
        default_bin_id="2",
        recyclable=True,
        category="Mechanical",
    ),
    1: PolymerMetadata(
        class_id=1,
        code="HDPE",
        name="High-Density Polyethylene",
        resin_id=2,
        bgr_color=(50, 205, 50),   # Lime Green
        hex_color="#32CD32",
        description="Milk jugs, shampoo/detergent bottles, rigid tubs",
        default_bin_id="2",
        recyclable=True,
        category="Mechanical",
    ),
    2: PolymerMetadata(
        class_id=2,
        code="PVC",
        name="Polyvinyl Chloride",
        resin_id=3,
        bgr_color=(200, 50, 200),  # Vivid Purple / Magenta
        hex_color="#C832C8",
        description="Pipes, blister packs, clear medical/plumbing tubing",
        default_bin_id="1",
        recyclable=False,  # PVC is specialized / non-standard in curbside
        category="Chemical",
    ),
    3: PolymerMetadata(
        class_id=3,
        code="LDPE",
        name="Low-Density Polyethylene",
        resin_id=4,
        bgr_color=(0, 215, 255),   # Bright Amber / Gold
        hex_color="#FFD700",
        description="Squeeze bottles, plastic films, grocery bags",
        default_bin_id="1",
        recyclable=True,
        category="Chemical",
    ),
    4: PolymerMetadata(
        class_id=4,
        code="PP",
        name="Polypropylene",
        resin_id=5,
        bgr_color=(0, 140, 255),   # Bright Orange
        hex_color="#FF8C00",
        description="Bottle caps, yogurt containers, microwavable ware",
        default_bin_id="2",
        recyclable=True,
        category="Mechanical",
    ),
    5: PolymerMetadata(
        class_id=5,
        code="PS",
        name="Polystyrene",
        resin_id=6,
        bgr_color=(80, 80, 240),   # Coral Red
        hex_color="#F05050",
        description="Disposable cutlery, foam cups/trays, CD cases",
        default_bin_id="1",
        recyclable=False,
        category="Chemical",
    ),
}

# Lookup map by polymer code string (e.g. "PET" -> PolymerMetadata)
POLYMER_BY_CODE: Dict[str, PolymerMetadata] = {
    meta.code: meta for meta in POLYMER_REGISTRY.values()
}


@dataclass
class BoundingBox:
    """Bounding box representations in pixel and normalized coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    x_center_norm: float = 0.0
    y_center_norm: float = 0.0
    width_norm: float = 0.0
    height_norm: float = 0.0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_int_xyxy(self) -> Tuple[int, int, int, int]:
        return int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2))


@dataclass
class Detection:
    """Represents an individual polymer detection in an image/frame."""
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    is_primary: bool = False
    metadata: Optional[PolymerMetadata] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "is_primary": self.is_primary,
            "bbox_pixels": {
                "x1": round(self.bbox.x1, 1),
                "y1": round(self.bbox.y1, 1),
                "x2": round(self.bbox.x2, 1),
                "y2": round(self.bbox.y2, 1),
                "width": round(self.bbox.width, 1),
                "height": round(self.bbox.height, 1),
            },
            "bbox_normalized": {
                "x_center": round(self.bbox.x_center_norm, 4),
                "y_center": round(self.bbox.y_center_norm, 4),
                "width": round(self.bbox.width_norm, 4),
                "height": round(self.bbox.height_norm, 4),
            },
        }


@dataclass
class RecyclingDecision:
    """
    Complete real-time recycling decision state for a single frame.

    Modularly designed to accommodate future hardware inputs (load cell weight)
    and output actuation (ESP32 bin servo angles, user credits/rewards).
    """
    status: str  # "VALID" or "INVALID / UNKNOWN"
    is_valid: bool
    primary_material: Optional[str]
    primary_confidence: float
    primary_detection: Optional[Detection]
    detections: List[Detection]
    confidence_threshold: float
    fps: float
    inference_time_ms: float
    timestamp: float = field(default_factory=time.time)
    frame_id: int = 0

    # Modular integration hooks for future hardware and business logic
    weight_grams: Optional[float] = None
    route_bin_id: Optional[str] = None
    reward_points: Optional[int] = None
    esp32_command: Optional[str] = None
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_detections(self) -> int:
        return len(self.detections)

    @property
    def class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for d in self.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts

    def to_dict(self) -> Dict[str, Any]:
        """Converts decision to a JSON-serializable dictionary."""
        return {
            "status": self.status,
            "is_valid": self.is_valid,
            "primary_material": self.primary_material,
            "primary_confidence": round(self.primary_confidence, 4) if self.primary_confidence else 0.0,
            "total_detections": self.total_detections,
            "class_counts": self.class_counts,
            "confidence_threshold": round(self.confidence_threshold, 4),
            "fps": round(self.fps, 2),
            "inference_time_ms": round(self.inference_time_ms, 2),
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "hardware": {
                "weight_grams": self.weight_grams,
                "route_bin_id": self.route_bin_id,
                "reward_points": self.reward_points,
                "esp32_command": self.esp32_command,
            },
            "detections": [d.to_dict() for d in self.detections],
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# Type aliases for modular event listeners
DecisionCallback = Callable[[RecyclingDecision], None]
HardwareHook = Callable[[RecyclingDecision], Optional[Dict[str, Any]]]


class DecisionEngine:
    """
    Evaluates raw detections against operational rules and produces
    structured `RecyclingDecision` packets with listener dispatching.
    """

    def __init__(
        self,
        default_conf_threshold: float = 0.60,
        allowed_classes: Optional[List[str]] = None,
    ) -> None:
        self.conf_threshold = default_conf_threshold
        self.allowed_classes = (
            allowed_classes
            if allowed_classes is not None
            else list(POLYMER_BY_CODE.keys())
        )
        self._decision_callbacks: List[DecisionCallback] = []
        self._hardware_hooks: List[HardwareHook] = []

    def set_confidence_threshold(self, threshold: float) -> None:
        """Dynamically adjusts the confidence threshold (clamped between 0.05 and 0.95)."""
        self.conf_threshold = max(0.05, min(0.95, float(threshold)))

    def register_callback(self, callback: DecisionCallback) -> None:
        """Registers a callback hook invoked on every decision."""
        self._decision_callbacks.append(callback)

    def register_hardware_hook(self, hook: HardwareHook) -> None:
        """Registers a hardware actuation hook (ESP32, load cell, etc.)."""
        self._hardware_hooks.append(hook)

    def evaluate(
        self,
        raw_detections: List[Detection],
        fps: float = 0.0,
        inference_time_ms: float = 0.0,
        frame_id: int = 0,
        conf_threshold: Optional[float] = None,
        candidate_detections: Optional[List[Detection]] = None,
        item_present: Optional[bool] = None,
    ) -> RecyclingDecision:
        """
        Evaluates detections for a frame.

        - Filters by confidence threshold and recognized polymer classes.
        - If detections exist: Status = VALID, highest-confidence is primary.
        - If raw detections exist but none pass the filters: INVALID / UNKNOWN.
        - If the frame contained no candidate detection at all: NO_DETECTION.
          This is distinct from INVALID / UNKNOWN: an empty platform must never
          be treated as an item that could be routed/rewarded.

        ``candidate_detections`` are detections that passed the geometric
        filters but stayed below the confidence threshold. When they are
        supplied and no detection is confident enough, the frame is reported as
        ``UNKNOWN``: an item is visible but its material could not be
        established. This is a strictly additive signal - when it is omitted
        the historical INVALID / UNKNOWN / NO_DETECTION behaviour is unchanged.

        ``item_present`` is an external presence signal (the HX711 load cell).
        When it is True and nothing could be identified, the frame is reported
        as ``UNSUPPORTED ITEM``: an object is provably on the platform but it is
        not one of the six supported polymers.
        """
        active_conf = conf_threshold if conf_threshold is not None else self.conf_threshold

        # Filter valid detections matching allowed polymer taxonomy and threshold
        valid_detections: List[Detection] = [
            d for d in raw_detections
            if d.confidence >= active_conf and d.class_name in self.allowed_classes
        ]

        # Sort descending by confidence
        valid_detections.sort(key=lambda d: d.confidence, reverse=True)

        if valid_detections:
            # Mark the highest-confidence detection as primary
            valid_detections[0].is_primary = True
            for d in valid_detections[1:]:
                d.is_primary = False

            primary = valid_detections[0]
            status = RecyclingStatus.VALID.value
            is_valid = True
            primary_material = primary.class_name
            primary_confidence = primary.confidence
            primary_det = primary

            # Default routing metadata: the machine has three physical bins,
            # addressed by number (1 = chemical, 2 = mechanical, 3 = rejected).
            meta = POLYMER_BY_CODE.get(primary_material)
            route_bin = meta.default_bin_id if meta else "3"
            route_category = meta.category if meta else "Rejected"
            esp32_cmd = f"ROUTE:{primary_material}:{route_bin}:{route_category}"
            # The authoritative points are computed by the reward engine once
            # the item is weighed (1 point per rupee); a detection alone
            # cannot know them, so the field stays unset here.
            reward_pts = None

        else:
            # No candidate detection at all means there is nothing on the
            # platform (or the detector rejected every box via the live ROI /
            # size filters). INVALID / UNKNOWN is reserved for a frame that
            # did contain a candidate object but no recognizable polymer, so
            # the intake pipeline can still offer it to the reject bin.
            if candidate_detections:
                # Something is visible but nothing is confident enough to name
                # the material.
                status = RecyclingStatus.UNKNOWN.value
            elif item_present:
                # A load is proven on the scale, yet no supported polymer was
                # identified: the item is not recyclable by this machine.
                status = RecyclingStatus.UNSUPPORTED_ITEM.value
            elif raw_detections:
                status = RecyclingStatus.INVALID_UNKNOWN.value
            else:
                status = RecyclingStatus.NO_DETECTION.value
            is_valid = False
            primary_material = None
            primary_confidence = 0.0
            primary_det = None
            route_bin = "3"
            esp32_cmd = "ROUTE:UNKNOWN:3:Rejected"
            reward_pts = 0

        decision = RecyclingDecision(
            status=status,
            is_valid=is_valid,
            primary_material=primary_material,
            primary_confidence=primary_confidence,
            primary_detection=primary_det,
            detections=valid_detections,
            confidence_threshold=active_conf,
            fps=fps,
            inference_time_ms=inference_time_ms,
            timestamp=time.time(),
            frame_id=frame_id,
            route_bin_id=route_bin,
            esp32_command=esp32_cmd,
            reward_points=reward_pts,
        )

        # Dispatch registered hardware hooks & callbacks
        for hook in self._hardware_hooks:
            try:
                hook_res = hook(decision)
                if hook_res and isinstance(hook_res, dict):
                    decision.extra_metadata.update(hook_res)
            except Exception as e:
                logger.warning("Error in hardware hook: %s", e)

        for callback in self._decision_callbacks:
            try:
                callback(decision)
            except Exception as e:
                logger.warning("Error in decision callback: %s", e)

        return decision
