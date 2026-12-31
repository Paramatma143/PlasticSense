"""
IR-triggered intake sessions for PlasticSense.

The IR sensor mounted beside the LCD is ACTIVE LOW (GPIO HIGH = beam clear /
no object, GPIO LOW = object present) and starts ONE intake session per
trigger edge.

IMPORTANT — detection is NOT actuation:

    This module only *stages* what the camera and the scale observed. It
    NEVER routes, NEVER moves the servo and NEVER records a transaction.
    The only action that authorises routing is the dashboard's
    "CONFIRM & PROCESS ITEM" button, which reaches the ESP32 through
    ``IntakePipelineService.process_current_item``.

Session rules:

    * Every new IR trigger starts exactly one session.
    * A LOW/HIGH transition during a session never cancels or resets it.
    * A trigger that arrives while a session is still running is ignored —
      sessions never overlap.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from ml.decision import RecyclingDecision
from plasticsense.config import STAGED_ITEM_TTL_S
from plasticsense.hardware.base import BaseESP32Interface, BaseWeightProvider
from plasticsense.hardware.lcd import (
    LCD_ERROR_DETECTION,
    LCD_ERROR_UNKNOWN,
    LCD_STATE_ERROR,
    LCD_STATE_PROCESSING,
)
from plasticsense.services.camera import CameraStreamService

logger = logging.getLogger(__name__)

# Session lifecycle.
SESSION_IDLE = "IDLE"        # idle: the next IR trigger starts a session
SESSION_STAGING = "STAGING"  # a session is running (waiting for a detection)
SESSION_STAGED = "STAGED"    # a detection was staged and awaits confirmation


@dataclass
class StagedItem:
    """An item staged by an IR intake session, awaiting manual confirmation.

    Holds the exact detection (frame + decision) plus the weight observed at
    staging time, so the dashboard can keep showing the material and the
    weight until the operator confirms the item.
    """

    session_id: str
    frame_id: int
    material: str
    confidence: float
    decision: RecyclingDecision
    raw_frame: Optional[np.ndarray] = None
    annotated_frame: Optional[np.ndarray] = None
    weight_grams: Optional[float] = None
    weight_kg: Optional[float] = None
    weight_is_mock: bool = False
    weight_available: bool = False
    weight_status: str = ""
    staged_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe summary (never contains raw frame buffers)."""
        return {
            "session_id": self.session_id,
            "frame_id": self.frame_id,
            "material": self.material,
            "confidence": round(float(self.confidence), 4),
            "weight_grams": self.weight_grams,
            "weight_kg": self.weight_kg,
            "weight_is_mock": self.weight_is_mock,
            "weight_available": self.weight_available,
            "weight_status": self.weight_status,
            "staged_at": self.staged_at,
        }


class IrIntakeSessionWorker:
    """Turns active-LOW IR triggers into intake sessions (detection only).

    The worker stages the detected polymer and the observed weight; the
    dashboard's confirmation button performs the routing. It never sends a
    route command, so the servo can only move on explicit operator action.
    """

    def __init__(
        self,
        camera: CameraStreamService,
        weight_provider: BaseWeightProvider,
        esp32_controller: Optional[BaseESP32Interface] = None,
        detection_timeout: float = 15.0,
        poll_interval: float = 0.1,
        staged_ttl_s: float = STAGED_ITEM_TTL_S,
    ) -> None:
        self.camera = camera
        self.weight_provider = weight_provider
        self.esp32_controller = esp32_controller
        self.detection_timeout = detection_timeout
        self.poll_interval = poll_interval
        self.staged_ttl_s = max(0.0, float(staged_ttl_s))

        self._stop = threading.Event()
        self._trigger = threading.Event()
        self._state_lock = threading.RLock()
        self._session_state = SESSION_IDLE
        self._session_id: Optional[str] = None
        self._baseline_frame_id = -1
        self._object_present = False
        self._pending: Optional[StagedItem] = None
        self._thread: Optional[threading.Thread] = None
        self._sessions_started = 0
        self._triggers_ignored = 0
        self._staged_items = 0

    # ------------------------------------------------------------------
    # IR events
    # ------------------------------------------------------------------
    def on_ir_event(self, detected: bool) -> None:
        """Handle one IR edge (True = object present, False = beam clear).

        The callback must stay short: no inference, no routing and no
        actuation happen here.
        """
        with self._state_lock:
            self._object_present = bool(detected)
            # An expired staged item must not block a fresh trigger.
            self._expire_pending_locked()

            if not detected:
                # A HIGH (clear) transition never cancels or resets a running
                # session: the session owns its own lifecycle.
                logger.info(
                    "IR reports no object; the running intake session is NOT "
                    "cancelled or reset."
                )
                return

            if self._session_state != SESSION_IDLE:
                # A session is running or an item is still waiting for the
                # operator's confirmation: a new trigger must never replace or
                # duplicate it.
                self._triggers_ignored += 1
                logger.info(
                    "IR trigger ignored: an intake session is already in "
                    "progress (state=%s).",
                    self._session_state,
                )
                return

            self._session_state = SESSION_STAGING
            self._session_id = f"IRS-{uuid.uuid4().hex[:8].upper()}"
            self._baseline_frame_id = self.camera.frame_count
            self._sessions_started += 1
            session_id = self._session_id
            logger.info(
                "IR detected an object; intake session %s started "
                "(detection only - no actuation).",
                session_id,
            )
            self._trigger.set()

    def _push_lcd(self, state: str, **values) -> None:
        """Best-effort LCD update from the session worker (never raises)."""
        send = getattr(self.esp32_controller, "send_lcd_message", None)
        if not callable(send):
            return
        try:
            send(state, **values)
        except Exception:
            logger.exception("LCD update from the IR session worker failed.")


    # ------------------------------------------------------------------
    # Thread lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="plasticsense-ir-intake",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._trigger.set()

        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

        self._thread = None
        with self._state_lock:
            self._session_state = SESSION_IDLE
            self._session_id = None

    # ------------------------------------------------------------------
    # Session helpers
    # ------------------------------------------------------------------
    def get_pending_item(self) -> Optional[StagedItem]:
        """The item staged by the last successful IR session (if still fresh)."""
        with self._state_lock:
            return self._expire_pending_locked()

    def get_pending(self, session_id: Optional[str]) -> Optional[StagedItem]:
        """The staged item matching ``session_id`` (None when not matching)."""
        if not session_id:
            return None
        with self._state_lock:
            pending = self._expire_pending_locked()
            if pending is None or pending.session_id != session_id:
                return None
            return pending

    def _expire_pending_locked(self) -> Optional[StagedItem]:
        """Drops a staged item past its confirmation TTL. Caller holds the lock.

        A staged detection is a frozen snapshot; it must never remain
        confirmable indefinitely after the operator/item has moved on.
        """
        pending = self._pending
        if pending is None:
            return None
        ttl = getattr(self, "staged_ttl_s", STAGED_ITEM_TTL_S)
        age = time.time() - pending.staged_at
        if ttl > 0.0 and age > ttl:
            self._pending = None
            if self._session_state == SESSION_STAGED:
                self._session_state = SESSION_IDLE
                self._session_id = None
            logger.warning(
                "Staged item %s (frame %s) expired after %.1fs (ttl %.1fs); "
                "it can no longer be confirmed.",
                pending.session_id, pending.frame_id, age, ttl,
            )
            return None
        return pending

    def complete_session(self, session_id: Optional[str]) -> bool:
        """Drops the staged item once its intake has been recorded.

        Returns True when the staged item was consumed. The item is only
        cleared for the matching session id, so a late confirmation for an
        older session can never discard a newer staged item.
        """
        if not session_id:
            return False
        with self._state_lock:
            pending = self._expire_pending_locked()
            if pending is None or pending.session_id != session_id:
                return False
            self._pending = None
            if self._session_state == SESSION_STAGED:
                self._session_state = SESSION_IDLE
            logger.info(
                "Intake session %s completed; staged item released.",
                session_id,
            )
            return True

    def get_state(self) -> Dict[str, Any]:
        """Diagnostic snapshot of the IR session state."""
        with self._state_lock:
            pending = self._expire_pending_locked()
            return {
                "session_state": self._session_state,
                "session_id": self._session_id,
                "object_present": self._object_present,
                "sessions_started": self._sessions_started,
                "triggers_ignored": self._triggers_ignored,
                "staged_items": self._staged_items,
                "pending": pending.to_dict() if pending is not None else None,
            }

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._trigger.wait(timeout=0.2):
                continue

            self._trigger.clear()
            if self._stop.is_set():
                break

            try:
                self._stage_pending_item()
            except Exception:
                logger.exception("IR intake session failed; nothing was actuated.")
                # Never leave the display (or the session) stuck on
                # "Processing": release both so the next item can be staged.
                with self._state_lock:
                    if self._session_state == SESSION_STAGING:
                        self._session_state = SESSION_IDLE
                        self._session_id = None
                self._push_lcd(LCD_STATE_ERROR, error_code=LCD_ERROR_UNKNOWN)

    def _stage_pending_item(self) -> Optional[StagedItem]:
        """Waits for a fresh valid detection and stages it for confirmation.

        Never routes, never actuates: a staged item only becomes a
        transaction when the operator confirms it in the dashboard.
        """
        with self._state_lock:
            baseline_frame_id = self._baseline_frame_id

        # The firmware already shows this on the IR edge; the command keeps
        # the display correct even if that local edge was missed.
        self._push_lcd(LCD_STATE_PROCESSING)

        deadline = time.monotonic() + self.detection_timeout
        while not self._stop.is_set() and time.monotonic() < deadline:
            # Demo/sample images must never stage a physical intake item.
            if self.camera.is_sample_mode:
                logger.info(
                    "IR intake session ignored: sample mode is active."
                )
                break

            raw_frame, annotated_frame, decision = (
                self.camera.get_current_frame_and_decision()
            )

            if (
                decision is not None
                and decision.is_valid
                and decision.primary_material
                and decision.frame_id > baseline_frame_id
            ):
                staged = self._build_staged_item(
                    raw_frame, annotated_frame, decision
                )
                with self._state_lock:
                    self._pending = staged
                    self._staged_items += 1
                    self._session_state = SESSION_STAGED
                logger.info(
                    "Intake session staged %s at %.1f%% confidence (frame %s); "
                    "awaiting manual confirmation (no actuation performed).",
                    staged.material,
                    staged.confidence * 100.0,
                    staged.frame_id,
                )
                return staged

            time.sleep(self.poll_interval)

        with self._state_lock:
            if self._session_state == SESSION_STAGING:
                self._session_state = SESSION_IDLE
                self._session_id = None

        self._push_lcd(LCD_STATE_ERROR, error_code=LCD_ERROR_DETECTION)

        logger.info(
            "IR intake session ended without a confirmed detection "
            "(timeout or unavailable detection); nothing was actuated."
        )
        return None

    def _build_staged_item(
        self,
        raw_frame: Optional[np.ndarray],
        annotated_frame: Optional[np.ndarray],
        decision: RecyclingDecision,
    ) -> StagedItem:
        """Builds the staged item, including the observed (never invented) weight."""
        with self._state_lock:
            session_id = self._session_id or f"IRS-{uuid.uuid4().hex[:8].upper()}"

        weight_state: Dict[str, Any] = {}
        try:
            weight_state = self.weight_provider.snapshot()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Weight snapshot failed while staging: %s", exc)
            weight_state = {
                "available": False,
                "weight_grams": None,
                "is_mock": False,
                "status_text": f"Weight sensor error: {exc}",
            }

        weight_grams = weight_state.get("weight_grams")
        weight_kg = (
            float(weight_grams) / 1000.0 if isinstance(weight_grams, (int, float)) else None
        )
        return StagedItem(
            session_id=session_id,
            frame_id=int(decision.frame_id),
            material=str(decision.primary_material),
            confidence=float(decision.primary_confidence),
            decision=decision,
            raw_frame=raw_frame,
            annotated_frame=annotated_frame,
            weight_grams=float(weight_grams) if isinstance(weight_grams, (int, float)) else None,
            weight_kg=weight_kg,
            weight_is_mock=bool(weight_state.get("is_mock")),
            weight_available=bool(weight_state.get("available")),
            weight_status=str(weight_state.get("status_text") or ""),
        )
