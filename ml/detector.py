#!/usr/bin/env python3
"""
Polymer YOLO Detector & Visual Annotation Engine.

Encapsulates YOLO inference on CUDA/CPU, structured detection extraction,
primary object resolution, and real-time Heads-Up Display (HUD) rendering.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from ultralytics import YOLO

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
from ml.foreground_guard import (
    DEFAULT_MIN_BOX_FOREGROUND,
    DEFAULT_STRONG_CONF,
    ForegroundState,
    foreground_changed_mask,
    foreground_rejection_reason,
)
from ml.platform_guard import (
    DEFAULT_MIN_BOX_COVERAGE as PLATFORM_MIN_BOX_COVERAGE,
    PlatformRegion,
    platform_rejection_reason,
)

logger = logging.getLogger("polymer_detector")

# Debug-only confidence floor used to surface sub-threshold predictions.
# Ultralytics drops every box below `conf` inside NMS, so a low floor is the
# only way to observe WHY an object was never reported.
DEBUG_RAW_MIN_CONF = 0.001

# Model-side confidence floor used when the UNKNOWN signal is enabled. Boxes
# between this value and the operating threshold are reported as *candidates*:
# they prove that "something is there" without establishing the material.
DEFAULT_CANDIDATE_CONF = 0.15


def filter_rejection_reason(
    x_center_norm: float,
    y_center_norm: float,
    width_norm: float,
    height_norm: float,
    roi: Optional[Tuple[float, float, float, float]] = None,
    min_box_area: float = 0.0,
    max_box_area: float = 1.0,
    min_roi_overlap: float = 0.0,
) -> Optional[str]:
    """Returns None when the box passes every live filter, else why it failed.

    The reason string is diagnostic only; it names the first filter that
    rejected the box so an operator can tell a ROI rejection apart from a
    size rejection.
    """
    width = max(0.0, float(width_norm))
    height = max(0.0, float(height_norm))
    area = width * height

    if roi is not None:
        rx1, ry1, rx2, ry2 = roi
        if not (rx1 <= x_center_norm <= rx2 and ry1 <= y_center_norm <= ry2):
            return (
                f"roi_center(={x_center_norm:.3f},{y_center_norm:.3f}) outside "
                f"roi({rx1:.3f},{ry1:.3f},{rx2:.3f},{ry2:.3f})"
            )
        if min_roi_overlap > 0.0:
            bx1 = x_center_norm - width / 2.0
            by1 = y_center_norm - height / 2.0
            bx2 = x_center_norm + width / 2.0
            by2 = y_center_norm + height / 2.0
            ix1 = max(bx1, rx1)
            iy1 = max(by1, ry1)
            ix2 = min(bx2, rx2)
            iy2 = min(by2, ry2)
            intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            overlap = 0.0 if area <= 0.0 else intersection / area
            if overlap < min_roi_overlap:
                return (
                    f"roi_overlap={overlap:.3f} < min_roi_overlap={min_roi_overlap:.2f}"
                )

    if min_box_area > 0.0 and area < min_box_area:
        return f"box_area={area:.4f} < min_box_area={min_box_area:.4f}"
    if max_box_area < 1.0 and area > max_box_area:
        return f"box_area={area:.4f} > max_box_area={max_box_area:.4f}"
    return None


def box_passes_filters(
    x_center_norm: float,
    y_center_norm: float,
    width_norm: float,
    height_norm: float,
    roi: Optional[Tuple[float, float, float, float]] = None,
    min_box_area: float = 0.0,
    max_box_area: float = 1.0,
    min_roi_overlap: float = 0.0,
) -> bool:
    """Pure ROI / size acceptance test used by live-camera inference.

    ``min_roi_overlap`` is the fraction of the detection box that must lie
    inside the ROI (0..1). A background/platform detection that covers the
    whole frame has a low overlap and a large ``max_box_area``, so it is
    rejected even when its center happens to fall inside the ROI.
    """
    return (
        filter_rejection_reason(
            x_center_norm,
            y_center_norm,
            width_norm,
            height_norm,
            roi=roi,
            min_box_area=min_box_area,
            max_box_area=max_box_area,
            min_roi_overlap=min_roi_overlap,
        )
        is None
    )


def describe_frame(frame: np.ndarray) -> str:
    """One-line geometry/colour summary of a captured frame.

    Used by the live debug log to prove that the camera delivers the expected
    resolution, a 3-channel BGR image and a non-degenerate colour signal.
    """
    if frame is None:
        return "frame=None"
    h, w = frame.shape[:2]
    if frame.ndim == 3 and frame.shape[2] == 3:
        channels = frame.reshape(-1, 3).astype(np.float32)
        mean_bgr = channels.mean(axis=0)
        saturation = channels.max(axis=1) - channels.min(axis=1)
        return (
            f"{w}x{h} dtype={frame.dtype} channels=3 "
            f"mean_bgr=({mean_bgr[0]:.1f},{mean_bgr[1]:.1f},{mean_bgr[2]:.1f}) "
            f"sat_mean={saturation.mean():.1f} sat_p99={np.percentile(saturation, 99):.0f}"
        )
    return f"{w}x{h} dtype={frame.dtype} channels={frame.shape[2] if frame.ndim == 3 else 1}"


class PolymerDetector:
    """
    Real-time inference engine and frame annotator for 6 plastic polymer types.
    """

    def __init__(
        self,
        weights_path: Union[str, Path] = "ml/runs/yolo11s_polymer_60ep/weights/best.pt",
        conf_threshold: float = 0.60,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
        imgsz: int = 640,
        decision_engine: Optional[DecisionEngine] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at: {self.weights_path.resolve()}"
            )

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz

        # Device selection: Auto-detect CUDA if available unless overridden
        if device is not None:
            self.device = device
        else:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        logger.info(
            "Loading YOLO model from %s on device: %s",
            self.weights_path,
            self.device,
        )
        self.model = YOLO(str(self.weights_path))

        # Retrieve device hardware name for display
        if "cuda" in str(self.device).lower() and torch.cuda.is_available():
            dev_idx = 0
            if ":" in str(self.device):
                try:
                    dev_idx = int(str(self.device).split(":")[1])
                except (ValueError, IndexError):
                    dev_idx = 0
            dev_name = torch.cuda.get_device_name(dev_idx)
            self.device_display_name = f"CUDA ({dev_name})"
        else:
            self.device_display_name = "CPU"

        # Verify classes
        self.class_names: Dict[int, str] = self.model.names
        logger.info("Detector initialized with classes: %s", self.class_names)

        # Decision engine
        self.decision_engine = (
            decision_engine
            if decision_engine is not None
            else DecisionEngine(default_conf_threshold=conf_threshold)
        )

        # Warm-up inference on device to eliminate first-frame latency spike
        self._warmup()

    def _warmup(self) -> None:
        """Executes a single dummy inference pass for warm-up."""
        try:
            dummy_img = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            self.model.predict(
                source=dummy_img,
                conf=self.conf_threshold,
                device=self.device,
                imgsz=self.imgsz,
                verbose=False,
            )
            logger.info("Model warm-up complete on %s", self.device)
        except Exception as e:
            logger.warning("Warm-up pass encountered an issue: %s", e)

    def set_confidence_threshold(self, threshold: float) -> None:
        """Dynamically updates confidence threshold."""
        self.conf_threshold = max(0.05, min(0.95, float(threshold)))
        self.decision_engine.set_confidence_threshold(self.conf_threshold)

    def predict_frame(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        fps: float = 0.0,
        frame_id: int = 0,
        roi: Optional[Tuple[float, float, float, float]] = None,
        min_box_area: float = 0.0,
        max_box_area: float = 1.0,
        min_roi_overlap: float = 0.0,
        platform_region: Optional[PlatformRegion] = None,
        platform_min_box_coverage: float = PLATFORM_MIN_BOX_COVERAGE,
        foreground_state: Optional[ForegroundState] = None,
        foreground_min_box_fraction: float = DEFAULT_MIN_BOX_FOREGROUND,
        foreground_strong_conf: float = DEFAULT_STRONG_CONF,
        detect_candidates: bool = False,
        candidate_conf: float = DEFAULT_CANDIDATE_CONF,
        debug: bool = False,
    ) -> RecyclingDecision:
        """
        Runs YOLO inference on a single BGR OpenCV frame and returns a RecyclingDecision.

        ``roi`` (normalized x1, y1, x2, y2), ``min_box_area`` / ``max_box_area``
        (normalized area) and ``min_roi_overlap`` (fraction of the box inside the
        ROI) are optional live-camera filters. When omitted, behaviour is
        unchanged. A detection is kept if its center lies inside the ROI, at
        least ``min_roi_overlap`` of it is inside the ROI, and its normalized
        area is within the configured size band.

        ``platform_region`` is an optional platform description detected in the
        frame (see :mod:`ml.platform_guard`). A detection box that swallows the
        platform is rejected as a background/platform false positive. A small
        object resting on the platform is never rejected by this guard.

        ``detect_candidates`` enables the UNKNOWN signal: boxes that pass the
        geometric filters but stay below the operating confidence threshold are
        reported to the decision engine as candidates. When nothing is
        confident enough but a candidate exists, the frame is classified as
        UNKNOWN ("an item is visible but its material is not established")
        instead of NO_DETECTION ("nothing is on the platform"). It is disabled
        by default so that historical behaviour is unchanged.

        ``debug`` is a diagnostic-only switch. It lowers the model-side
        confidence floor so that SUB-THRESHOLD predictions become observable,
        and logs every raw prediction (class id, class name, confidence,
        bounding box) together with the filter that rejected it. The returned
        decision is bit-for-bit identical to the non-debug path: boxes below
        ``active_conf`` are logged but never reach the decision engine.
        """
        active_conf = (
            conf_threshold if conf_threshold is not None else self.conf_threshold
        )
        active_iou = (
            iou_threshold if iou_threshold is not None else self.iou_threshold
        )

        img_h, img_w = frame.shape[:2]

        t0 = time.perf_counter()
        # Ultralytics inference. In debug mode the model-side floor is lowered
        # so that boxes below the operating threshold survive NMS and can be
        # reported; they are filtered out again before the decision engine.
        model_conf = active_conf
        if detect_candidates:
            model_conf = min(model_conf, candidate_conf)
        if debug:
            model_conf = min(model_conf, DEBUG_RAW_MIN_CONF)
        results = self.model.predict(
            source=frame,
            conf=model_conf,
            iou=active_iou,
            device=self.device,
            imgsz=self.imgsz,
            verbose=False,
        )
        inference_time_ms = (time.perf_counter() - t0) * 1000.0

        raw_detections: List[Detection] = []
        candidate_detections: List[Detection] = []
        raw_box_count = 0
        kept_count = 0
        below_threshold_count = 0
        rejected_count = 0

        # Foreground guard is computed once per frame (baseline difference).
        foreground_mask = (
            foreground_changed_mask(foreground_state.baseline_gray, frame)
            if foreground_state is not None
            else None
        )

        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                raw_box_count = len(boxes)
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    cls_name = self.class_names.get(cls_id, f"Class_{cls_id}")
                    conf = float(box.conf[0].item())

                    xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                    xywhn = box.xywhn[0].tolist()  # [x_c, y_c, w_n, h_n]

                    # Live-camera ROI / minimum-size filtering.
                    rejection = filter_rejection_reason(
                        xywhn[0], xywhn[1], xywhn[2], xywhn[3],
                        roi=roi, min_box_area=min_box_area,
                        max_box_area=max_box_area,
                        min_roi_overlap=min_roi_overlap,
                    )
                    if rejection is not None:
                        rejected_count += 1
                        if debug:
                            logger.info(
                                "YOLO raw frame=%s DROP class_id=%d class=%s "
                                "conf=%.4f xyxy=[%.1f,%.1f,%.1f,%.1f] "
                                "xywhn=[%.3f,%.3f,%.3f,%.3f] reason=%s",
                                frame_id, cls_id, cls_name, conf,
                                xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                                xywhn[0], xywhn[1], xywhn[2], xywhn[3],
                                rejection,
                            )
                        continue

                    # Platform guard: a box that swallows the bright, flat
                    # weighing surface is a background false positive.
                    platform_rejection = platform_rejection_reason(
                        xywhn[0], xywhn[1], xywhn[2], xywhn[3],
                        region=platform_region,
                        min_box_coverage=platform_min_box_coverage,
                    )
                    if platform_rejection is not None:
                        rejected_count += 1
                        if debug:
                            logger.info(
                                "YOLO raw frame=%s DROP class_id=%d class=%s "
                                "conf=%.4f xyxy=[%.1f,%.1f,%.1f,%.1f] "
                                "xywhn=[%.3f,%.3f,%.3f,%.3f] reason=%s",
                                frame_id, cls_id, cls_name, conf,
                                xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                                xywhn[0], xywhn[1], xywhn[2], xywhn[3],
                                platform_rejection,
                            )
                        continue

                    # Foreground guard: a marginal box that shows no difference
                    # from the empty-platform baseline is the platform/background.
                    foreground_rejection = foreground_rejection_reason(
                        xywhn[0], xywhn[1], xywhn[2], xywhn[3], conf,
                        state=foreground_state,
                        changed_mask=foreground_mask,
                        min_box_foreground=foreground_min_box_fraction,
                        strong_conf=foreground_strong_conf,
                    )
                    if foreground_rejection is not None:
                        rejected_count += 1
                        if debug:
                            logger.info(
                                "YOLO raw frame=%s DROP class_id=%d class=%s "
                                "conf=%.4f xyxy=[%.1f,%.1f,%.1f,%.1f] "
                                "xywhn=[%.3f,%.3f,%.3f,%.3f] reason=%s",
                                frame_id, cls_id, cls_name, conf,
                                xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                                xywhn[0], xywhn[1], xywhn[2], xywhn[3],
                                foreground_rejection,
                            )
                        continue

                    bbox = BoundingBox(
                        x1=max(0.0, min(float(img_w), float(xyxy[0]))),
                        y1=max(0.0, min(float(img_h), float(xyxy[1]))),
                        x2=max(0.0, min(float(img_w), float(xyxy[2]))),
                        y2=max(0.0, min(float(img_h), float(xyxy[3]))),
                        x_center_norm=float(xywhn[0]),
                        y_center_norm=float(xywhn[1]),
                        width_norm=float(xywhn[2]),
                        height_norm=float(xywhn[3]),
                    )

                    metadata = POLYMER_BY_CODE.get(cls_name)

                    detection = Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox=bbox,
                        is_primary=False,
                        metadata=metadata,
                    )

                    if conf < active_conf:
                        # Sub-threshold prediction. It is never promoted into the
                        # decision, but when ``detect_candidates`` is enabled it
                        # is reported as a *candidate* so the frame can be
                        # classified as UNKNOWN (an item is visible, its
                        # material is not established) instead of NO_DETECTION.
                        below_threshold_count += 1
                        if detect_candidates:
                            candidate_detections.append(detection)
                        if debug:
                            logger.info(
                                "YOLO raw frame=%s LOWCONF class_id=%d class=%s "
                                "conf=%.4f xyxy=[%.1f,%.1f,%.1f,%.1f] "
                                "xywhn=[%.3f,%.3f,%.3f,%.3f] reason=below_conf_threshold"
                                "(%.2f)",
                                frame_id, cls_id, cls_name, conf,
                                xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                                xywhn[0], xywhn[1], xywhn[2], xywhn[3],
                                active_conf,
                            )
                        continue

                    raw_detections.append(detection)
                    kept_count += 1
                    if debug:
                        logger.info(
                            "YOLO raw frame=%s KEEP class_id=%d class=%s "
                            "conf=%.4f xyxy=[%.1f,%.1f,%.1f,%.1f] "
                            "xywhn=[%.3f,%.3f,%.3f,%.3f]",
                            frame_id, cls_id, cls_name, conf,
                            xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                            xywhn[0], xywhn[1], xywhn[2], xywhn[3],
                        )

        if debug:
            logger.info(
                "YOLO raw summary frame=%s %s raw_boxes=%d kept=%d "
                "below_conf=%d filter_rejected=%d conf_threshold=%.2f "
                "iou=%.2f roi=%s min_box_area=%.4f max_box_area=%.4f "
                "min_roi_overlap=%.2f inference_ms=%.1f",
                frame_id,
                describe_frame(frame),
                raw_box_count,
                kept_count,
                below_threshold_count,
                rejected_count,
                active_conf,
                active_iou,
                roi,
                min_box_area,
                max_box_area,
                min_roi_overlap,
                inference_time_ms,
            )

        decision = self.decision_engine.evaluate(
            raw_detections=raw_detections,
            fps=fps,
            inference_time_ms=inference_time_ms,
            frame_id=frame_id,
            conf_threshold=active_conf,
            candidate_detections=candidate_detections if detect_candidates else None,
        )

        if debug:
            logger.info(
                "Decision frame=%s status=%s is_valid=%s material=%s "
                "conf=%.4f detections=%d",
                frame_id,
                decision.status,
                decision.is_valid,
                decision.primary_material,
                decision.primary_confidence,
                len(decision.detections),
            )

        return decision

    def annotate_frame(
        self,
        frame: np.ndarray,
        decision: RecyclingDecision,
        show_hud: bool = True,
        show_controls: bool = True,
    ) -> np.ndarray:
        """
        Draws bounding boxes, primary item highlights, and top/bottom HUD overlays.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # 1. Draw Bounding Boxes for all detected objects
        for detection in decision.detections:
            meta = detection.metadata or POLYMER_BY_CODE.get(detection.class_name)
            box_color = meta.bgr_color if meta else (0, 255, 0)
            is_primary = detection.is_primary

            x1, y1, x2, y2 = detection.bbox.to_int_xyxy()

            # Ensure coords within frame
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            if is_primary:
                # Primary Detection: High-emphasis double border
                thickness = 3
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)
                cv2.rectangle(
                    annotated,
                    (max(0, x1 - 2), max(0, y1 - 2)),
                    (min(w - 1, x2 + 2), min(h - 1, y2 + 2)),
                    (255, 255, 255),
                    1,
                )

                # Corner accent markers
                corner_len = min(20, int((x2 - x1) * 0.25), int((y2 - y1) * 0.25))
                if corner_len > 4:
                    accent_color = (255, 255, 255)
                    # Top-left
                    cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), accent_color, 4)
                    cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), accent_color, 4)
                    # Top-right
                    cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), accent_color, 4)
                    cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), accent_color, 4)
                    # Bottom-left
                    cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), accent_color, 4)
                    cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), accent_color, 4)
                    # Bottom-right
                    cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), accent_color, 4)
                    cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), accent_color, 4)

                label_text = f"[PRIMARY] {detection.class_name}: {detection.confidence:.1%}"
            else:
                # Secondary Detection: Standard border
                thickness = 2
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)
                label_text = f"{detection.class_name}: {detection.confidence:.1%}"

            # Render Label tag with contrast background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55 if is_primary else 0.50
            font_thickness = 2 if is_primary else 1

            (tw, th), baseline = cv2.getTextSize(
                label_text, font, font_scale, font_thickness
            )

            tag_y1 = max(0, y1 - th - baseline - 6)
            tag_y2 = y1
            tag_x1 = x1
            tag_x2 = min(w, x1 + tw + 10)

            # Background rectangle for text
            cv2.rectangle(
                annotated,
                (tag_x1, tag_y1),
                (tag_x2, tag_y2),
                box_color,
                cv2.FILLED,
            )

            # Contrast text color (white or black depending on box color luminance)
            text_color = (255, 255, 255)
            cv2.putText(
                annotated,
                label_text,
                (tag_x1 + 5, tag_y2 - baseline - 3),
                font,
                font_scale,
                text_color,
                font_thickness,
                cv2.LINE_AA,
            )

        # 2. Render Heads-Up Display (HUD)
        if show_hud:
            self._render_hud(annotated, decision)

        # 3. Render Bottom Keyboard Controls bar
        if show_controls:
            self._render_footer(annotated, decision)

        return annotated

    def _render_hud(self, img: np.ndarray, decision: RecyclingDecision) -> None:
        """Renders the top status bar and telemetry HUD overlay."""
        h, w = img.shape[:2]
        hud_height = 80

        # Semi-transparent dark header banner
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_height), (18, 18, 22), cv2.FILLED)
        cv2.addWeighted(overlay, 0.88, img, 0.12, 0, img)

        font = cv2.FONT_HERSHEY_SIMPLEX

        # --- A. Status Badge (Left Section) ---
        if decision.is_valid:
            status_bg = (35, 140, 45)  # Rich Green
            status_border = (80, 220, 95)
            badge_text = f"VALID: {decision.primary_material}"
            detail_text = f"Primary: {decision.primary_confidence:.1%} (Total: {decision.total_detections})"
        else:
            status_bg = (25, 25, 175)  # Crimson Red
            status_border = (60, 60, 240)
            if decision.status == RecyclingStatus.UNKNOWN.value:
                badge_text = "UNKNOWN"
                detail_text = "Item visible, material not established"
            elif decision.status == RecyclingStatus.UNSUPPORTED_ITEM.value:
                badge_text = "UNSUPPORTED ITEM"
                detail_text = "Item present but not a supported polymer"
            elif decision.status == RecyclingStatus.NO_DETECTION.value:
                badge_text = "NO ITEM DETECTED"
                detail_text = "Nothing detected in view"
            else:
                badge_text = "INVALID / UNKNOWN"
                detail_text = "No recognized polymer above threshold"

        badge_w = 260
        badge_h = 42
        bx1, by1 = 12, 10
        bx2, by2 = bx1 + badge_w, by1 + badge_h

        # Draw Status Pill
        cv2.rectangle(img, (bx1, by1), (bx2, by2), status_bg, cv2.FILLED)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), status_border, 2)

        cv2.putText(
            img,
            badge_text,
            (bx1 + 10, by1 + 28),
            font,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            img,
            detail_text,
            (bx1 + 2, by2 + 18),
            font,
            0.42,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        # --- B. Telemetry & Metrics (Right Section) ---
        # Device & Model
        model_str = f"Model: YOLO11s | {self.device_display_name}"
        fps_str = f"FPS: {decision.fps:.1f} ({decision.inference_time_ms:.1f}ms)"
        conf_str = f"Conf Thresh: {decision.confidence_threshold:.2f}"

        # Align to right
        (tw_m, _), _ = cv2.getTextSize(model_str, font, 0.45, 1)
        (tw_f, _), _ = cv2.getTextSize(fps_str, font, 0.52, 2)
        (tw_c, _), _ = cv2.getTextSize(conf_str, font, 0.45, 1)

        rx = w - 16
        cv2.putText(
            img,
            fps_str,
            (rx - tw_f, 26),
            font,
            0.52,
            (50, 255, 120),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            model_str,
            (rx - tw_m, 48),
            font,
            0.45,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            conf_str,
            (rx - tw_c, 68),
            font,
            0.45,
            (255, 215, 0),
            1,
            cv2.LINE_AA,
        )

    def _render_footer(self, img: np.ndarray, decision: RecyclingDecision) -> None:
        """Renders the bottom navigation and keybindings footer."""
        h, w = img.shape[:2]
        footer_height = 26
        fy1 = h - footer_height

        # Semi-transparent bottom bar
        overlay = img.copy()
        cv2.rectangle(overlay, (0, fy1), (w, h), (12, 12, 16), cv2.FILLED)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

        footer_text = (
            f"[Q] Quit  |  [+/-] Conf ({decision.confidence_threshold:.2f})  |  "
            f"[S] Snapshot  |  [6 Classes: PET, HDPE, PVC, LDPE, PP, PS]"
        )
        cv2.putText(
            img,
            footer_text,
            (14, h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
