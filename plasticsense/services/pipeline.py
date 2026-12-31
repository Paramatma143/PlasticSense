"""
Single-Item Plastic Intake Processing Pipeline for PlasticSense.

Orchestrates the complete 6-stage lifecycle:
1. Camera Capture & YOLO11s Detection
2. Polymer Validation & Primary Resolution (PET, HDPE, PVC, LDPE, PP, PS)
3. Weight Acquisition (real HX711 serial telemetry; fails closed when no
   fresh valid reading — or an explicitly-enabled demo provider in mock mode)
4. Routing & Recycling Classification (Mechanical vs Chemical vs Rejected)
5. Dynamic Reward Payout Calculation (1 point per rupee)
6. Persistence to Storage as exactly ONE 'COMPLETED' (or 'REJECTED') Record &
   Actuator Dispatch (ESP32)

The machine has exactly three physical bins: 1 (chemical), 2 (mechanical) and
3 (rejected / manual sort). An item that cannot be classified is only routed
to the reject bin when a valid weight measurement proves that an item is
actually present; it never earns a reward.
"""

from __future__ import annotations

import base64
import datetime
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np

from ml.decision import RecyclingDecision, RecyclingStatus
from ml.detector import box_passes_filters
from plasticsense.config import (
    BIN_REJECTED,
    LIVE_DECISION_MAX_AGE_S,
    STAGED_ITEM_TTL_S,
    WEIGHT_ZERO_TOLERANCE_G,
)
from plasticsense.hardware.base import BaseESP32Interface, BaseWeightProvider, WeightUnavailableError
from plasticsense.hardware.esp32_interface import MockESP32Controller
from plasticsense.hardware.lcd import (
    LCD_ERROR_DETECTION,
    LCD_ERROR_ROUTE,
    LCD_ERROR_SAVE,
    LCD_ERROR_WEIGHT,
    LCD_STATE_ERROR,
    LCD_STATE_PROCESSING,
    LCD_STATE_RESULT,
)
from plasticsense.hardware.weight_provider import MockWeightProvider
from plasticsense.services.camera import CameraStreamService
from plasticsense.services.reward import RewardCalculator, RewardResult
from plasticsense.services.routing import RoutingEngine, RoutingResult
from plasticsense.storage.db import ProcessedItemRecord, StorageManager

logger = logging.getLogger("plasticsense.pipeline")

# Operator guidance attached to known firmware/route failure reasons so the
# website explains WHAT to fix instead of showing a generic routing error.
_ROUTE_FAILURE_HINTS = {
    "ERROR:SERVO_POWER_NOT_READY": (
        " Servo power safety lock: the firmware intentionally refuses to move "
        "the servo until its external supply and common ground are verified. "
        "After wiring is verified, set SERVO_POWER_READY=true in "
        "~/PlasticSense-ESP32/src/main.cpp and reflash."
    ),
    "ERROR:UNKNOWN_ROUTE_CATEGORY": (
        " The category was rejected by the firmware — backend and firmware "
        "category names disagree."
    ),
    "ERROR:INVALID_BIN_ID": (
        " The device refused the bin id: the firmware running on the ESP32 "
        "predates the three-bin protocol and still expects the legacy ids "
        "(BIN_1_PET, BIN_2_HDPE, ...) instead of the physical bin numbers "
        "1, 2 and 3. Reflash the three-bin firmware: "
        "cd ~/PlasticSense-ESP32 && pio run -t upload."
    ),
    "ERROR:HX711_NOT_READY": " HX711 is not ready; check the load-cell wiring.",
}


@dataclass
class ProcessingStepInfo:
    """Individual stepped execution stage info for the UI stepper."""
    step_number: int
    step_name: str
    status: str  # "DONE", "PROCESSING", "PENDING", "FAILED"
    title: str
    description: str
    details: Dict[str, Any]


@dataclass
class ProcessingResult:
    """Complete outcome of the single-item intake pipeline."""
    success: bool
    status_message: str
    transaction_id: Optional[str]
    polymer_code: Optional[str]
    polymer_name: Optional[str]
    polymer_color: Optional[str]
    confidence: float
    confidence_formatted: str
    weight_grams: Optional[float]
    weight_kg: Optional[float]
    weight_formatted: str
    is_mock_weight: bool
    category: str  # "Mechanical", "Chemical" or "Rejected"
    bin_id: str
    bin_label: str
    process_description: str
    reward_amount: float
    reward_formatted: str
    reward_points: float
    item_id: Optional[int]
    snapshot_base64: Optional[str]
    steps: list[Dict[str, Any]]
    error: Optional[str] = None
    is_rejected: bool = False
    points_synced: bool = False
    points_message: str = ""
    total_points: float = 0.0
    # Explicit operator-facing detection state for this intake:
    # "VALID", "NO ITEM DETECTED", "UNKNOWN" or "UNSUPPORTED ITEM".
    detection_state: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "status_message": self.status_message,
            "transaction_id": self.transaction_id,
            "polymer_code": self.polymer_code,
            "polymer_name": self.polymer_name,
            "polymer_color": self.polymer_color,
            "confidence": self.confidence,
            "confidence_formatted": self.confidence_formatted,
            "weight_grams": self.weight_grams,
            "weight_kg": self.weight_kg,
            "weight_formatted": self.weight_formatted,
            "is_mock_weight": self.is_mock_weight,
            "category": self.category,
            "bin_id": self.bin_id,
            "bin_label": self.bin_label,
            "process_description": self.process_description,
            "reward_amount": self.reward_amount,
            "reward_formatted": self.reward_formatted,
            "reward_points": self.reward_points,
            "item_id": self.item_id,
            "snapshot_base64": self.snapshot_base64,
            "steps": self.steps,
            "error": self.error,
            "is_rejected": self.is_rejected,
            "points_synced": self.points_synced,
            "points_message": self.points_message,
            "total_points": self.total_points,
            "detection_state": self.detection_state,
        }


class IntakePipelineService:
    """
    Main service executing the single-object plastic identification and intake transaction.
    """

    def __init__(
        self,
        camera_service: CameraStreamService,
        storage_manager: StorageManager,
        weight_provider: Optional[BaseWeightProvider] = None,
        esp32_controller: Optional[BaseESP32Interface] = None,
        routing_engine: Optional[RoutingEngine] = None,
        reward_calculator: Optional[RewardCalculator] = None,
    ) -> None:
        self.camera_service = camera_service
        self.storage = storage_manager
        self.weight_provider = weight_provider or MockWeightProvider()
        self.esp32 = esp32_controller or MockESP32Controller()
        self.routing = routing_engine or RoutingEngine()
        self.reward_calc = reward_calculator or RewardCalculator()

    # ------------------------------------------------------------------
    # LCD flow (best effort: a display problem must never fail an intake)
    # ------------------------------------------------------------------
    def _lcd(self, state: str, **values) -> bool:
        send = getattr(self.esp32, "send_lcd_message", None)
        if not callable(send):
            return False
        try:
            return bool(send(state, **values))
        except Exception:
            logger.exception("LCD update failed; the intake continues.")
            return False

    def _lcd_error(self, code: str) -> None:
        self._lcd(LCD_STATE_ERROR, error_code=code)

    def _confirmed_detection_rejection_reason(
        self,
        decision: RecyclingDecision,
        *,
        staged: Optional[Any],
        override_frame: Optional[np.ndarray],
    ) -> Optional[str]:
        """Why this confirmation must be refused before any transaction.

        Returns an operator-facing message, or None when the detection may be
        processed. Uploads (explicit override frames) bypass live-only checks.
        """
        if override_frame is not None:
            return None

        now = time.time()
        if staged is not None:
            staged_at = getattr(staged, "staged_at", None)
            if (
                staged_at is not None
                and STAGED_ITEM_TTL_S > 0.0
                and (now - staged_at) > STAGED_ITEM_TTL_S
            ):
                return (
                    f"The staged detection is {now - staged_at:.0f}s old "
                    f"(limit {STAGED_ITEM_TTL_S:.0f}s). Remove the item, place "
                    "it on the platform again and retry. No transaction was "
                    "recorded."
                )
        else:
            detected_at = getattr(decision, "timestamp", None)
            if (
                detected_at is not None
                and LIVE_DECISION_MAX_AGE_S > 0.0
                and (now - detected_at) > LIVE_DECISION_MAX_AGE_S
            ):
                return (
                    "The camera detection is stale. Place the item in view "
                    "again and retry. No transaction was recorded."
                )

        if (
            not decision.is_valid
            and decision.status in (
                RecyclingStatus.NO_DETECTION.value,
                RecyclingStatus.NO_ITEM_DETECTED.value,
            )
        ):
            return (
                "No item detected on the platform. Place a PET/HDPE/PVC/LDPE/"
                "PP/PS item in the camera placement area and retry. No "
                "transaction was recorded."
            )

        # Defense in depth for frozen/staged or legacy detections: the primary
        # box must still satisfy the live ROI/platform-size filters.
        detection = getattr(decision, "primary_detection", None)
        bbox = getattr(detection, "bbox", None) if detection is not None else None
        if bbox is not None and bbox.width_norm > 0.0 and bbox.height_norm > 0.0:
            if getattr(self.camera_service, "is_sample_mode", False):
                return None
            # Transaction safeguard, independent of the live-camera display
            # filters (those may be disabled to keep real items detectable):
            # a box covering most of the frame is the platform/background and
            # must never authorise routing or a reward.
            intake_max_box_area = min(
                getattr(self.camera_service, "max_box_area", 1.0), 0.50
            )
            passes = box_passes_filters(
                bbox.x_center_norm,
                bbox.y_center_norm,
                bbox.width_norm,
                bbox.height_norm,
                roi=getattr(self.camera_service, "roi", None),
                min_box_area=getattr(self.camera_service, "min_box_area", 0.0),
                max_box_area=intake_max_box_area,
                min_roi_overlap=getattr(self.camera_service, "min_roi_overlap", 0.0),
            )
            if not passes:
                return (
                    "The confirmed detection is outside the camera's item "
                    "placement area (or covers the platform/background). Place "
                    "the item in the marked area and retry. No transaction was "
                    "recorded."
                )
        return None

    def process_current_item(
        self,
        override_frame: Optional[np.ndarray] = None,
        frame_id: Optional[int] = None,
        staged: Optional[Any] = None,
    ) -> ProcessingResult:
        """
        Executes single plastic item intake workflow:
        Camera -> Detection -> Plastic Type -> Weight Calculation -> Reward -> Result -> Storage.

        ``frame_id`` associates the intake action with the exact camera frame
        and detection decision the user confirmed in the UI (optional; upload
        and legacy callers omit it and consume the current live state).

        ``staged`` is the item staged by an IR intake session. When present,
        its detection (frame + decision) is consumed as-is so the confirmed
        material is exactly the one the operator saw. Staging NEVER routes:
        this method is the only place where the ESP32 is commanded, and it
        only happens after the operator confirmed the item.
        """
        steps: list[Dict[str, Any]] = []
        logger.info("Intake processing started (override_frame=%s, frame_id=%s, staged=%s)",
                    override_frame is not None, frame_id, staged is not None)

        # The operator confirmed this item: the display shows the processing
        # screen until the transaction either completes or fails.
        self._lcd(LCD_STATE_PROCESSING)

        # Stage 1: Frame Acquisition & YOLO11s Detection
        if override_frame is not None:
            annotated_frame, decision = self.camera_service.detect_single_image(override_frame)
            raw_frame = override_frame
        elif staged is not None:
            # IR-staged item: consume the exact detection that was staged.
            raw_frame = getattr(staged, "raw_frame", None)
            annotated_frame = getattr(staged, "annotated_frame", None)
            decision = getattr(staged, "decision", None)
            if raw_frame is None:
                raw_frame = annotated_frame
        elif frame_id is not None:
            raw_frame, annotated_frame, decision = (
                self.camera_service.get_current_frame_and_decision(requested_frame_id=frame_id)
            )
        else:
            raw_frame, annotated_frame, decision = self.camera_service.get_current_frame_and_decision()

        if decision is None or raw_frame is None:
            logger.error(
                "Intake aborted: no frame/decision available (frame_id=%s).", frame_id
            )
            self._lcd_error(LCD_ERROR_DETECTION)
            return ProcessingResult(
                success=False,
                status_message="Camera or detection stream not available.",
                transaction_id=None,
                polymer_code=None,
                polymer_name=None,
                polymer_color=None,
                confidence=0.0,
                confidence_formatted="0.0%",
                weight_grams=None,
                weight_kg=None,
                weight_formatted="—",
                is_mock_weight=False,
                category="Unknown",
                bin_id=BIN_REJECTED,
                bin_label="Rejected / Manual Sort",
                process_description="Detection failure",
                reward_amount=0.0,
                reward_formatted="₹0.00",
                reward_points=0.0,
                item_id=None,
                snapshot_base64=None,
                steps=[],
                error="No video feed or frame received",
            )

        # Stage 2: Validation check (VALID vs INVALID / UNKNOWN)
        logger.info(
            "Intake frame decision: frame_id=%s status=%s valid=%s material=%s conf=%.3f threshold=%.2f",
            decision.frame_id,
            decision.status,
            decision.is_valid,
            decision.primary_material,
            decision.primary_confidence,
            decision.confidence_threshold,
        )

        # Revalidate the confirmed detection before any weight/route/DB work.
        # A staged snapshot or displayed frame may have aged out, or may predate
        # the live ROI/platform filters. None of these may authorise a
        # transaction for a frame that no longer shows a valid item.
        no_item_reason = self._confirmed_detection_rejection_reason(
            decision, staged=staged, override_frame=override_frame,
        )
        if no_item_reason is not None:
            logger.error(
                "Intake aborted before weighing/routing: %s "
                "(frame_id=%s, status=%s). No transaction recorded.",
                no_item_reason, getattr(decision, "frame_id", None), decision.status,
            )
            self._lcd_error(LCD_ERROR_DETECTION)
            return ProcessingResult(
                success=False,
                status_message=no_item_reason,
                transaction_id=None,
                polymer_code=None,
                polymer_name=None,
                polymer_color=None,
                confidence=0.0,
                confidence_formatted="0.0%",
                weight_grams=None,
                weight_kg=None,
                weight_formatted="—",
                is_mock_weight=False,
                category="Unknown",
                bin_id=BIN_REJECTED,
                bin_label="Rejected / Manual Sort",
                process_description="No valid item detected",
                reward_amount=0.0,
                reward_formatted="₹0.00",
                reward_points=0.0,
                item_id=None,
                snapshot_base64=None,
                steps=[],
                error="no_valid_item",
                detection_state=RecyclingStatus.NO_ITEM_DETECTED.value,
            )

        # An unclassifiable item is NOT dropped silently: it becomes a reject
        # candidate. It is only physically routed to bin 3 once a valid
        # measurement proves that an item is actually on the platform.
        rejected_candidate = not (decision.is_valid and decision.primary_material)

        if rejected_candidate:
            logger.info(
                "Intake classified as REJECT candidate (status=%s, material=%s).",
                decision.status,
                decision.primary_material,
            )
            # Two distinct operational situations, kept apart on purpose:
            #   UNKNOWN          - something IS on the platform, but its material
            #                      could not be established from the image.
            #   UNSUPPORTED ITEM - a load is proven on the scale, yet the item is
            #                      not one of the six supported polymers.
            if decision.status == RecyclingStatus.UNKNOWN.value:
                detection_state = RecyclingStatus.UNKNOWN.value
                identification_message = (
                    "An object is visible on the platform, but its material "
                    "could not be established (Status: UNKNOWN). It will be "
                    "routed to the rejected bin and earns no reward."
                )
            else:
                detection_state = RecyclingStatus.UNSUPPORTED_ITEM.value
                identification_message = (
                    "The item on the platform is not one of the supported "
                    "polymers (PET, HDPE, PVC, LDPE, PP, PS) - Status: "
                    "UNSUPPORTED ITEM. It will be routed to the rejected bin "
                    "and earns no reward."
                )
            steps.append({
                "step": 1,
                "title": "Plastic Identification",
                "status": "FAILED",
                "message": identification_message,
            })
            polymer_code = "UNKNOWN"
            confidence = decision.primary_confidence
            routing_info = self.routing.rejected_result(
                polymer_code="UNKNOWN",
                polymer_name="Unidentified Waste",
                process_description=(
                    "Rejected: item could not be classified as PET, HDPE, PVC, "
                    "LDPE, PP or PS."
                ),
            )
        else:
            polymer_code = decision.primary_material
            confidence = decision.primary_confidence
            logger.info(
                "Intake detection accepted: %s at %.1f%% confidence (threshold %.1f%%)",
                polymer_code,
                confidence * 100.0,
                decision.confidence_threshold * 100.0,
            )

            # Step 1 Success: Plastic Identified
            routing_info = self.routing.determine_route(polymer_code)
            logger.info(
                "Intake routing: %s -> bin=%s (%s) category=%s",
                polymer_code,
                routing_info.bin_id,
                routing_info.bin_label,
                routing_info.category,
            )
            steps.append({
                "step": 1,
                "title": "Plastic Identified",
                "status": "DONE",
                "message": f"Identified as {polymer_code} ({routing_info.polymer_name}) with {confidence * 100:.1f}% confidence.",
                "polymer": polymer_code,
                "confidence": round(confidence, 4),
            })

        # Step 2: Weight Measurement (real HX711 telemetry or explicitly-enabled demo)
        # Fails closed: no fresh, valid reading => NO actuation, NO record.
        try:
            weight_reading = self.weight_provider.get_weight(polymer_code)
        except WeightUnavailableError as exc:
            logger.error(
                "Intake aborted before routing/actuation: weight unavailable (%s). "
                "No transaction recorded.",
                exc,
            )
            self._lcd_error(LCD_ERROR_WEIGHT)
            if rejected_candidate:
                steps.append({
                    "step": 2,
                    "title": "Weight Measurement",
                    "status": "FAILED",
                    "message": (
                        f"{exc} The item cannot be routed to the rejected bin "
                        "without a proven load. Nothing was recorded."
                    ),
                })
                return ProcessingResult(
                    success=False,
                    status_message=(
                        "Item is not recyclable/recognized and no valid weight "
                        f"was measured, so it was NOT routed to the rejected "
                        f"bin: {exc}"
                    ),
                    transaction_id=None,
                    polymer_code=polymer_code,
                    polymer_name=routing_info.polymer_name,
                    polymer_color=routing_info.bin_color,
                    confidence=round(confidence, 4),
                    confidence_formatted=f"{confidence * 100:.1f}%",
                    weight_grams=None,
                    weight_kg=None,
                    weight_formatted="Sensor unavailable",
                    is_mock_weight=False,
                    category=routing_info.category,
                    bin_id=BIN_REJECTED,
                    bin_label=routing_info.bin_label,
                    process_description=routing_info.process_description,
                    reward_amount=0.0,
                    reward_formatted="₹0.00",
                    reward_points=0.0,
                    item_id=None,
                    snapshot_base64=None,
                    steps=steps,
                    error="weight_unavailable",
                    is_rejected=True,
                )
            steps.append({
                "step": 2,
                "title": "Weight Measurement",
                "status": "FAILED",
                "message": f"{exc} Transaction not recorded.",
            })
            return ProcessingResult(
                success=False,
                status_message=f"Weight measurement unavailable: {exc}",
                transaction_id=None,
                polymer_code=polymer_code,
                polymer_name=routing_info.polymer_name,
                polymer_color=routing_info.bin_color,
                confidence=round(confidence, 4),
                confidence_formatted=f"{confidence * 100:.1f}%",
                weight_grams=None,
                weight_kg=None,
                weight_formatted="Sensor unavailable",
                is_mock_weight=False,
                category=routing_info.category,
                bin_id=BIN_REJECTED,
                bin_label=routing_info.bin_label,
                process_description=routing_info.process_description,
                reward_amount=0.0,
                reward_formatted="₹0.00",
                reward_points=0.0,
                item_id=None,
                snapshot_base64=None,
                steps=steps,
                error="weight_unavailable",
            )

        if weight_reading.is_mock:
            step2_message = (
                f"Demo Weight: {weight_reading.weight_grams:.1f} g "
                "(simulated — not a hardware measurement)"
            )
        else:
            # Near-zero on a REAL scale means no load: the item the camera saw
            # is not on the platform (or the scale needs attention). Recording
            # 0.0 g as a weighed item would misrepresent the measurement.
            if weight_reading.weight_grams <= WEIGHT_ZERO_TOLERANCE_G:
                logger.error(
                    "Intake aborted before routing/actuation: real weight "
                    "%.3f g <= zero tolerance %.3f g (no item load on the "
                    "scale). No transaction recorded.",
                    weight_reading.weight_grams,
                    WEIGHT_ZERO_TOLERANCE_G,
                )
                self._lcd_error(LCD_ERROR_WEIGHT)
                steps.append({
                    "step": 2,
                    "title": "Weight Measurement",
                    "status": "FAILED",
                    "message": (
                        f"Scale reads {weight_reading.weight_grams:.1f} g "
                        f"(~0 g, tolerance +/-{WEIGHT_ZERO_TOLERANCE_G:g} g): "
                        "no item load detected. Place the item on the scale "
                        "and retry. Transaction not recorded."
                    ),
                })
                return ProcessingResult(
                    success=False,
                    status_message=(
                        "No item load detected: the scale reads "
                        f"{weight_reading.weight_grams:.1f} g (~0 g). Place the "
                        "item on the scale (and tare if the empty platform "
                        "does not read zero), then retry."
                    ),
                    transaction_id=None,
                    polymer_code=polymer_code,
                    polymer_name=routing_info.polymer_name,
                    polymer_color=routing_info.bin_color,
                    confidence=round(confidence, 4),
                    confidence_formatted=f"{confidence * 100:.1f}%",
                    weight_grams=weight_reading.weight_grams,
                    weight_kg=weight_reading.weight_kg,
                    weight_formatted=f"{weight_reading.weight_grams:.1f} g",
                    is_mock_weight=False,
                    category=routing_info.category,
                    bin_id=BIN_REJECTED,
                    bin_label=routing_info.bin_label,
                    process_description=routing_info.process_description,
                    reward_amount=0.0,
                    reward_formatted="₹0.00",
                    reward_points=0.0,
                    item_id=None,
                    snapshot_base64=None,
                    steps=steps,
                    error="weight_no_load",
                    is_rejected=rejected_candidate,
                )
            weight_age_s = max(0.0, time.time() - weight_reading.timestamp)
            step2_message = (
                f"Measured Weight: {weight_reading.weight_grams:.1f} g "
                f"({weight_reading.weight_kg:.4f} kg, fresh {weight_age_s:.1f}s ago)"
            )
        steps.append({
            "step": 2,
            "title": "Weight Measurement",
            "status": "DONE",
            "message": step2_message,
            "weight_grams": weight_reading.weight_grams,
            "is_mock": weight_reading.is_mock,
            "hardware_connected": weight_reading.sensor_connected,
        })

        # Step 3: Reward Calculation & Routing Category
        if rejected_candidate:
            # A rejected item never earns a reward and never earns points.
            reward_info = RewardResult(
                amount=0.0,
                formatted="₹0.00",
                points=0.0,
                rate_per_kg=0.0,
                base_reward=0.0,
                weight_reward=0.0,
            )
            steps.append({
                "step": 3,
                "title": "Reward & Routing Calculation",
                "status": "DONE",
                "message": (
                    f"Rejected item -> bin {routing_info.bin_id} "
                    f"({routing_info.bin_label}) | Reward: {reward_info.formatted} "
                    "(no points for rejected items)"
                ),
                "category": routing_info.category,
                "bin_id": routing_info.bin_id,
                "reward": reward_info.amount,
                "reward_formatted": reward_info.formatted,
            })
        else:
            reward_info = self.reward_calc.calculate_reward(
                polymer_code, weight_reading.weight_grams
            )
            steps.append({
                "step": 3,
                "title": "Reward & Routing Calculation",
                "status": "DONE",
                "message": (
                    f"Classified for {routing_info.category} Recycling -> bin "
                    f"{routing_info.bin_id} ({routing_info.bin_label}) | Reward: "
                    f"{reward_info.formatted} | Points: {reward_info.points:g}"
                ),
                "category": routing_info.category,
                "bin_id": routing_info.bin_id,
                "reward": reward_info.amount,
                "reward_formatted": reward_info.formatted,
                "points": reward_info.points,
            })

        # Step 4: Actuation Dispatch (ESP32)
        esp32_status = self.esp32.get_status()
        logger.info(
            "ESP32 controller: mode=%s connected=%s port=%s",
            esp32_status.get("mode") or esp32_status.get("name"),
            esp32_status.get("connected"),
            esp32_status.get("port"),
        )
        route_ok = self.esp32.send_route_command(
            polymer_code,
            routing_info.category,
            routing_info.bin_id,
        )

        if not route_ok:
            reason = getattr(self.esp32, "last_route_failure", None) or (
                "no acknowledgement received"
            )
            logger.error(
                "ESP32 actuation not acknowledged for %s -> %s (%s); "
                "transaction NOT saved and no reward issued.",
                polymer_code,
                routing_info.bin_id,
                reason,
            )
            self._lcd_error(LCD_ERROR_ROUTE)
            hint = _ROUTE_FAILURE_HINTS.get(reason, "")
            raise RuntimeError(
                f"ESP32 routing failed ({reason}); ROUTE_COMPLETE was not "
                f"confirmed — transaction was not saved as completed.{hint}"
            )

        # Step 5: Save exactly ONE transaction record into persistence layer
        now_ts = time.time()
        dt_now = datetime.datetime.fromtimestamp(now_ts)
        txn_id = f"TXN-{int(now_ts)}-{uuid.uuid4().hex[:6].upper()}"
        record_status = "REJECTED" if rejected_candidate else "COMPLETED"

        record = ProcessedItemRecord(
            transaction_id=txn_id,
            timestamp=now_ts,
            datetime_str=dt_now.strftime("%Y-%m-%d %H:%M:%S"),
            time_str=dt_now.strftime("%H:%M"),
            polymer_code=polymer_code,
            polymer_name=routing_info.polymer_name,
            confidence=round(confidence, 4),
            confidence_pct=f"{confidence * 100:.1f}%",
            weight_grams=weight_reading.weight_grams,
            weight_kg=weight_reading.weight_kg,
            category=routing_info.category,
            bin_id=routing_info.bin_id,
            reward_amount=reward_info.amount,
            reward_formatted=f"₹{reward_info.amount:.2f}",
            # 1 point per rupee of reward (rejected items earn nothing).
            points=reward_info.points,
            # Demo/mock weight must never be persisted as a real measurement.
            is_demo=1 if weight_reading.is_mock else 0,
            status=record_status,
            notes=f"{routing_info.process_description} | Processed via PlasticSense V1",
        )
        try:
            item_id = self.storage.log_processed_item(record)
        except Exception as exc:
            # No record, no points, no success claim — and the intake lock is
            # released by the caller so the operator can retry safely.
            logger.exception(
                "Persistence failed for %s -> %s; nothing was recorded.",
                polymer_code,
                routing_info.bin_id,
            )
            self._lcd_error(LCD_ERROR_SAVE)
            raise RuntimeError(
                f"Transaction could not be saved ({exc}); the item was routed "
                "but NOT recorded and no points were awarded. Please retry."
            ) from exc

        logger.info(
            "Transaction persisted: transaction_id=%s item_id=%s status=%s "
            "polymer=%s bin=%s reward=%.2f points=%.2f",
            txn_id,
            item_id,
            record_status,
            polymer_code,
            routing_info.bin_id,
            reward_info.amount,
            reward_info.points,
        )

        # Display the ACTUAL recorded values on the device. Sent only after the
        # record exists, so the LCD can never show a result for an unsaved
        # transaction.
        self._lcd(
            LCD_STATE_RESULT,
            weight_grams=weight_reading.weight_grams,
            reward_rs=reward_info.amount,
            points=reward_info.points,
        )

        # Step 6: Points display sync (only AFTER the record was persisted, so
        # the device can never show points for a transaction that was not saved)
        points_synced = False
        points_message = ""
        total_points = self.storage.get_total_points()
        if not rejected_candidate:
            send_points = getattr(self.esp32, "send_points", None)
            if callable(send_points):
                points_synced = bool(send_points(reward_info.points, total_points))
                if points_synced:
                    points_message = (
                        f"Points sent to the device: +{reward_info.points:g} "
                        f"(total {total_points:g})."
                    )
                else:
                    points_message = (
                        "The points could not be pushed to the device display "
                        "(transaction was saved; the display keeps the previous "
                        "total)."
                    )
            else:
                points_message = (
                    "This controller has no points display; points were recorded "
                    "in the ledger only."
                )
        else:
            points_message = "No points awarded for a rejected item."

        # Generate base64 thumbnail of snapshot for instant display
        snapshot_b64 = None
        if annotated_frame is not None:
            try:
                thumb = cv2.resize(annotated_frame, (320, 240))
                ret, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ret:
                    snapshot_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
            except Exception as e:
                logger.debug("Thumbnail encoding note: %s", e)

        if rejected_candidate:
            status_message = (
                f"Item rejected ({detection_state}): it could not be identified "
                "as a recyclable polymer, so it was routed to the rejected bin "
                "and no reward was issued."
            )
        else:
            status_message = "Plastic item successfully processed and recorded!"
            detection_state = RecyclingStatus.VALID.value

        result = ProcessingResult(
            success=True,
            status_message=status_message,
            transaction_id=txn_id,
            polymer_code=polymer_code,
            polymer_name=routing_info.polymer_name,
            polymer_color=routing_info.bin_color,
            confidence=round(confidence, 4),
            confidence_formatted=f"{confidence * 100:.1f}%",
            weight_grams=weight_reading.weight_grams,
            weight_kg=weight_reading.weight_kg,
            weight_formatted=f"{weight_reading.weight_grams:.1f} g",
            is_mock_weight=weight_reading.is_mock,
            category=routing_info.category,
            bin_id=routing_info.bin_id,
            bin_label=routing_info.bin_label,
            process_description=routing_info.process_description,
            reward_amount=reward_info.amount,
            reward_formatted=f"₹{reward_info.amount:.2f}",
            reward_points=reward_info.points,
            item_id=item_id,
            snapshot_base64=snapshot_b64,
            steps=steps,
            error=None,
            is_rejected=rejected_candidate,
            points_synced=points_synced,
            points_message=points_message,
            total_points=total_points,
            detection_state=detection_state,
        )
        logger.info(
            "ProcessingResult: success=%s rejected=%s transaction_id=%s polymer=%s bin=%s "
            "weight=%.1fg mock_weight=%s points=%.2f total_points=%.2f points_synced=%s error=%s",
            result.success,
            result.is_rejected,
            result.transaction_id,
            result.polymer_code,
            result.bin_id,
            result.weight_grams,
            result.is_mock_weight,
            result.reward_points,
            result.total_points,
            result.points_synced,
            result.error,
        )
        return result
