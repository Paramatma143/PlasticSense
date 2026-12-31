"""
ESP32 Serial & Actuator Interface for PlasticSense.

- MockESP32Controller: simulated actuator for development/tests. Explicitly
  reports is_connected() = False and labels every dispatch as MOCK so it can
  never be mistaken for successful physical actuation.
- ESP32SerialController: USB serial interface speaking the firmware protocol
  implemented in ~/PlasticSense-ESP32/src/main.cpp:

      host -> firmware:  ROUTE:<polymer_code>:<bin_id>:<category>\\n
                         POINTS:<earned>:<total>\\n (points counters)
                         LCD:<state>[:<values>]\\n (validated display flow)
                         TARE\\n                  (re-zero empty platform)
                         WEIGHT\\n                (on-demand reading)
       firmware -> host:  ROUTE_COMPLETE        (actuation finished, servo home)
                         ROUTE_COMPLETE:<polymer>:<bin_id> (echoed request)
                         POINTS_COMPLETE:<earned>:<total>
                         LCD_OK:<STATE> / LCD_ERROR:<REASON>
                         TARE_COMPLETE         (tare finished)
                         WEIGHT:<value> g      (HX711 telemetry, 1 Hz stream)
                         IR_INIT:<0|1>         (boot-time IR level, not an edge)
                         IR_STATE:<0|1>        (raw IR GPIO level, 1=HIGH/clear,
                                                0=LOW/object detected)
                         OBJECT_DETECTED       (IR edge: object present, LOW)
                         NO_OBJECT             (IR edge: beam clear, HIGH)
                         ERROR:... / ROUTE_ERROR... (command failed)
                         ignored noise:        ROUTE_ACCEPTED:..., SERVO_POSITION:...,
                                                boot banners, READY, PONG

The bin id is the physical bin number: "1" (chemical), "2" (mechanical) or
"3" (rejected / manual sort).

A background reader thread owns the serial port after connect(): it parses
WEIGHT telemetry continuously (with freshness timestamps and plausibility
validation) and delivers command acknowledgements to waiting senders.
Connection is established via connect() (invoked once at application startup);
constructing the controller never grabs the serial port as a side effect.
"""

from __future__ import annotations

import logging
import os
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from plasticsense.config import (
    LEGACY_BIN_ID_MAP,
    WEIGHT_MAX_G,
    WEIGHT_MIN_G,
    WEIGHT_STALE_AFTER_S,
)
from plasticsense.hardware.base import BaseESP32Interface
from plasticsense.hardware.lcd import build_lcd_command, parse_lcd_ack

logger = logging.getLogger(__name__)

# Auto-detected serial candidates, used only when no explicit port is configured.
AUTO_DETECT_PORTS = ("/dev/ttyUSB1", "/dev/ttyUSB0", "/dev/ttyACM0", "/dev/ttyACM1")

# ---------------------------------------------------------------------------
# Bin ids
# ---------------------------------------------------------------------------
# The firmware (~/PlasticSense-ESP32/src/main.cpp) accepts the bin id as a
# single character and only these three values:
#   "1" = chemical, "2" = mechanical, "3" = rejected (manual sort)
# Anything else is refused by the firmware with ERROR:INVALID_BIN_ID, so the
# host resolves the bin id here and never puts an unsupported id on the wire.
VALID_BIN_IDS: Tuple[str, ...] = ("1", "2", "3")


def normalize_bin_id(bin_id: Any) -> Optional[str]:
    """Resolves a bin id to the physical bin number the firmware understands.

    Accepts the physical numbers ("1", "2", "3") and their integer form, and
    translates the legacy string ids ("BIN_2_HDPE", "BIN_REJECT", ...) through
    ``LEGACY_BIN_ID_MAP``.

    Returns None when the id does not address one of the three physical bins,
    so an invalid id is rejected by the host instead of being sent to the
    firmware (which would answer ERROR:INVALID_BIN_ID and waste the item).
    """
    if bin_id is None or isinstance(bin_id, bool):
        return None
    if isinstance(bin_id, int):
        text = str(bin_id)
    else:
        text = str(bin_id).strip()
    if not text:
        return None
    if text in VALID_BIN_IDS:
        return text
    mapped = LEGACY_BIN_ID_MAP.get(text)
    if mapped in VALID_BIN_IDS:
        return mapped
    return None


# ---------------------------------------------------------------------------
# IR sensor polarity
# ---------------------------------------------------------------------------
# The IR module mounted beside the LCD is ACTIVE LOW:
#   GPIO HIGH (1) -> beam clear, no object in front of the sensor
#   GPIO LOW  (0) -> beam broken, an object is present
#
# The firmware (~/PlasticSense-ESP32/src/main.cpp) reports the raw level as
# "IR_STATE: <0|1>" and follows it with the semantic event
# ("OBJECT_DETECTED" when LOW, "NO_OBJECT" when HIGH). Both encodings are
# accepted here and must agree: LOW == object present.
IR_ACTIVE_LOW = True
IR_LEVEL_CLEAR = 1       # HIGH: beam clear
IR_LEVEL_TRIGGERED = 0   # LOW: object detected

# WEIGHT:<token> [optional g unit]
_WEIGHT_LINE_RE = re.compile(r"^WEIGHT:\s*(\S+)(?:\s+([gG]))?\s*$")


def parse_weight_telemetry(line: str) -> Tuple[str, Optional[float]]:
    """Parses a firmware WEIGHT telemetry line.

    Returns (status, value) where status is one of:
      "ok"          - valid reading inside the plausibility window
      "malformed"   - not a WEIGHT:<number> line
      "non_finite"  - NaN / +/-inf
      "implausible" - finite but outside [WEIGHT_MIN_G, WEIGHT_MAX_G]
    """
    match = _WEIGHT_LINE_RE.match(line.strip())
    if not match:
        return ("malformed", None)
    try:
        value = float(match.group(1))
    except (TypeError, ValueError):
        return ("malformed", None)
    if not math.isfinite(value):
        return ("non_finite", None)
    if value < WEIGHT_MIN_G or value > WEIGHT_MAX_G:
        return ("implausible", value)
    return ("ok", value)


class MockESP32Controller(BaseESP32Interface):
    """Mock controller for development/tests without physical ESP32 hardware.

    IMPORTANT: Explicitly reports is_connected() = False and marks every route
    as simulated so dashboard telemetry and logs can never misrepresent it as
    physical actuation.
    """

    def __init__(self) -> None:
        self.command_log: List[Dict[str, Any]] = []
        # LCD updates are recorded separately: they are display-only and must
        # never be mistaken for a route/actuation command.
        self.lcd_log: List[Dict[str, Any]] = []
        # Same contract as the serial controller: the reason of the last
        # failed route (None while the last route succeeded).
        self.last_route_failure: Optional[str] = None
        self.last_lcd_failure: Optional[str] = None

    def is_connected(self) -> bool:
        return False

    def send_route_command(
        self,
        polymer_code: str,
        category: str,
        bin_id: str,
    ) -> bool:
        resolved_bin_id = normalize_bin_id(bin_id)
        if resolved_bin_id is None:
            self.last_route_failure = (
                f"invalid bin id {bin_id!r} "
                f"(expected one of {', '.join(VALID_BIN_IDS)})"
            )
            logger.error(
                "Refusing to route %s: %s.",
                polymer_code,
                self.last_route_failure,
            )
            return False

        payload = {
            "polymer": polymer_code,
            "category": category,
            "bin_id": resolved_bin_id,
            "command_string": f"ROUTE:{polymer_code}:{resolved_bin_id}:{category}",
        }
        self.command_log.append(payload)
        self.last_route_failure = None
        logger.info(
            "MOCK route (no physical actuation): %s", payload["command_string"]
        )
        return True

    def send_points(self, earned_points: float, total_points: float) -> bool:
        """Simulated points push (no physical display is actuated)."""
        payload = {
            "earned_points": earned_points,
            "total_points": total_points,
            "command_string": f"POINTS:{earned_points}:{total_points}",
        }
        self.command_log.append(payload)
        logger.info("MOCK points push: %s", payload["command_string"])
        return True

    def send_lcd_message(
        self,
        state: str,
        *,
        weight_grams: Optional[float] = None,
        reward_rs: Optional[float] = None,
        points: Optional[float] = None,
        error_code: Optional[str] = None,
        timeout: float = 2.0,
    ) -> bool:
        """Simulated LCD update (validated exactly like the serial link)."""
        try:
            command = build_lcd_command(
                state,
                weight_grams=weight_grams,
                reward_rs=reward_rs,
                points=points,
                error_code=error_code,
            )
        except ValueError as exc:
            self.last_lcd_failure = str(exc)
            logger.error("Refusing an invalid LCD command (%s); nothing sent.", exc)
            return False

        self.lcd_log.append({"state": state, "command_string": command})
        self.last_lcd_failure = None
        logger.info("MOCK LCD update: %s", command)
        return True

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "Mock ESP32 Controller",
            "connected": False,
            "status_text": "Mock Mode",
            "mode": "Mock (no physical actuation)",
            "port": "None",
            "baudrate": 115200,
            "last_command": self.command_log[-1] if self.command_log else None,
            "details": "Simulated routing only; servo was NOT physically actuated.",
        }


class ESP32SerialController(BaseESP32Interface):
    """USB serial interface with route-completion acknowledgement."""

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        timeout: float = 1.0,
        route_timeout: float = 15.0,
        ready_timeout: float = 12.0,
        weight_stale_after_s: float = WEIGHT_STALE_AFTER_S,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.route_timeout = route_timeout
        self.ready_timeout = ready_timeout
        self.weight_stale_after_s = weight_stale_after_s
        self.serial_connection: Optional[Any] = None
        self._connected = False
        self._command_lock = threading.Lock()

        # Receive-side state, owned by the background reader thread.
        self._rx_lock = threading.Lock()
        self._reader_thread: Optional[threading.Thread] = None
        self._reader_running = False
        self._ack_event = threading.Event()
        self._ack_pending = False
        self._ack_line: Optional[str] = None

        # Latest validated WEIGHT telemetry.
        self._weight_grams: Optional[float] = None
        self._weight_mono: Optional[float] = None
        self._weight_wall: Optional[float] = None
        self._weight_seq = 0
        self._weight_rejected = 0
        self._weight_last_reject: Optional[Tuple[str, str]] = None
        self._last_reject_log = 0.0

        # Human/machine-readable reason for the most recent route failure
        # (None while the last route succeeded). Surfaced to the website so a
        # blocked servo or firmware error is never shown as a generic failure.
        self.last_route_failure: Optional[str] = None
        # Same for the points push to the LCD.
        self.last_points_failure: Optional[str] = None
        # Same for the LCD flow updates.
        self.last_lcd_failure: Optional[str] = None
        # Actual firmware reply / transport outcome for the most recent tare
        # attempt (None while the last tare succeeded). Surfaced to the website
        # so HX711_NOT_READY / TARE_UNSTABLE / TARE_FAILED stay visible instead
        # of being masked by a generic "no acknowledgement" message.
        self.last_tare_failure: Optional[str] = None
        self._last_hw_status_log = 0.0
        # IR events are dispatched by the existing serial reader.
        self._ir_callback = None
        self._ir_state: Optional[bool] = None
        self._ir_raw_level: Optional[int] = None

    def connect(self) -> bool:
        """Opens the serial port (idempotent).

        An explicitly configured port is authoritative: if it cannot be opened
        the controller reports disconnected instead of silently switching to a
        different device.
        """
        if self.is_connected():
            return True

        candidates = [self.port] if self.port else list(AUTO_DETECT_PORTS)

        try:
            import serial
        except ImportError:
            logger.error(
                "pyserial is not installed; ESP32 serial connection unavailable."
            )
            return False

        for candidate in candidates:
            if not candidate or (os.name != "nt" and not Path(candidate).exists()):
                logger.warning(
                    "ESP32 serial port %s does not exist.", candidate
                )
                continue

            try:
                try:
                    conn = serial.Serial(
                        candidate,
                        self.baudrate,
                        timeout=self.timeout,
                        **({"exclusive": True} if os.name != "nt" else {}),
                    )
                except TypeError:
                    # Older pyserial without POSIX exclusive locking.
                    conn = serial.Serial(
                        candidate, self.baudrate, timeout=self.timeout
                    )
                self.serial_connection = conn
                self.port = candidate
                self._connected = True
                logger.info(
                    "Connected to ESP32 on %s (baud=%d)", candidate, self.baudrate
                )
                try:
                    self._wait_for_firmware_ready()
                except Exception:
                    logger.exception(
                        "ESP32 ready-wait failed; continuing with the open connection."
                    )
                self._start_reader()
                return True
            except Exception as exc:
                logger.error(
                    "Could not open ESP32 serial port %s (%s). Is another process "
                    "(e.g. 'pio device monitor' or a previous app instance) using it?",
                    candidate,
                    exc,
                )

        self._connected = False
        logger.warning("ESP32 serial device not found or unavailable.")
        return False

    def _wait_for_firmware_ready(self) -> None:
        """Absorbs a possible boot reset caused by opening the port.

        Best-effort only: if the firmware is already booted (WEIGHT telemetry)
        or prints READY we proceed immediately; on a silent port we return
        quickly instead of stalling startup.
        """
        deadline = time.monotonic() + self.ready_timeout
        saw_traffic = False
        outcome = "no firmware output observed"
        try:
            while time.monotonic() < deadline:
                raw = self.serial_connection.readline()
                if not raw:
                    if not saw_traffic:
                        break  # Silent port: do not stall startup.
                    continue
                saw_traffic = True
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line == "READY":
                    outcome = "firmware READY observed"
                    break
                if line.startswith("WEIGHT:"):
                    outcome = "firmware already running (WEIGHT telemetry observed)"
                    break
                # Banners / other boot output: keep waiting for READY.
        finally:
            try:
                self.serial_connection.reset_input_buffer()
            except Exception:
                pass

        if outcome.startswith("no firmware"):
            logger.warning(
                "ESP32 on %s: %s within %.1fs; continuing and will require "
                "ROUTE_COMPLETE acknowledgement on the first route command.",
                self.port,
                outcome,
                self.ready_timeout,
            )
        else:
            logger.info("ESP32 on %s: %s", self.port, outcome)

    def close(self) -> None:
        """Stops the reader thread and closes the serial port."""
        self._stop_reader()
        conn = self.serial_connection
        self._connected = False
        if conn is None:
            return
        try:
            if getattr(conn, "is_open", True):
                conn.close()
        except Exception:
            logger.exception("Error closing ESP32 serial port.")
        finally:
            self.serial_connection = None
            logger.info("ESP32 serial port %s closed.", self.port)

    # ------------------------------------------------------------------
    # Background reader (single owner of serial reads)
    # ------------------------------------------------------------------
    def _start_reader(self) -> None:
        if self._reader_thread is not None and self._reader_thread.is_alive():
            return
        if self.serial_connection is None:
            return
        self._reader_running = True
        self._reader_thread = threading.Thread(
            target=self._reader_loop, name="esp32-rx", daemon=True
        )
        self._reader_thread.start()
        logger.debug("ESP32 reader thread started on %s", self.port)

    def _ensure_reader(self) -> None:
        if self._reader_thread is None or not self._reader_thread.is_alive():
            self._start_reader()

    def _stop_reader(self) -> None:
        self._reader_running = False
        thread = self._reader_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.5 * max(self.timeout, 1.0))
        self._reader_thread = None

    def _reader_loop(self) -> None:
        while self._reader_running:
            try:
                conn = self.serial_connection
                if conn is None:
                    break
                raw = conn.readline()
            except Exception as exc:
                if self._reader_running:
                    logger.error(
                        "ESP32 serial read failed (%s); marking disconnected.", exc
                    )
                    with self._rx_lock:
                        self._connected = False
                break
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            self._handle_line(line)
        logger.debug("ESP32 reader thread stopped on %s", self.port)
    def set_ir_callback(self, callback) -> None:
        """Register a callback for IR sensor state transitions.

        The callback receives True when an object is detected and False
        when the sensor reports no object. Only genuine transitions are
        forwarded: the firmware prints the raw level AND the semantic event
        for the same edge, and a running intake session must never be
        restarted by that duplicate notification.
        """
        with self._rx_lock:
            self._ir_callback = callback

    @staticmethod
    def ir_level_to_detected(level: int) -> bool:
        """Maps a raw IR GPIO level to "an object is present".

        The IR module is ACTIVE LOW: HIGH (1) means the beam is clear
        (no object), LOW (0) means the beam is broken (object detected).
        """
        if IR_ACTIVE_LOW:
            return int(level) == IR_LEVEL_TRIGGERED
        return int(level) == IR_LEVEL_CLEAR

    def get_ir_state(self) -> Dict[str, Any]:
        """Current IR sensor state (raw level + derived object flag)."""
        with self._rx_lock:
            return {
                "object_present": self._ir_state,
                "raw_level": self._ir_raw_level,
                "active_low": IR_ACTIVE_LOW,
            }

    def _dispatch_ir_state(self, detected: bool) -> None:
        """Forwards an IR state change to the registered callback.

        The firmware reports one physical edge twice (raw level line plus
        semantic event line); only the first of those is a transition, so the
        callback fires exactly once per real edge.
        """
        with self._rx_lock:
            changed = detected != self._ir_state
            self._ir_state = detected
            callback = self._ir_callback

        if not changed or callback is None:
            return

        try:
            callback(detected)
        except Exception:
            logger.exception("IR event callback failed.")

    def _handle_line(self, line: str) -> None:
        """Routes one firmware line to telemetry state or a pending waiter."""
        if not line:
            return

        # IR messages are produced by the firmware when the sensor changes
        # state. Copy the callback under the lock, then invoke it outside the
        # lock so application code cannot block serial acknowledgement handling.
        if line == "OBJECT_DETECTED":
            self._dispatch_ir_state(True)
            return

        if line == "NO_OBJECT":
            self._dispatch_ir_state(False)
            return

        if line.startswith("IR_INIT:"):
            # Boot-time level report: establishes the initial state but is not
            # a trigger edge, so the IR callback must not fire (an item already
            # present at boot must not start an intake session).
            raw_level = line.split(":", 1)[1].strip()
            try:
                level = int(raw_level)
            except ValueError:
                logger.warning("Ignoring malformed IR_INIT line: %r", line)
                return
            with self._rx_lock:
                self._ir_raw_level = level
                self._ir_state = self.ir_level_to_detected(level)
            return

        if line.startswith("IR_STATE:"):
            raw_level = line.split(":", 1)[1].strip()
            try:
                level = int(raw_level)
            except ValueError:
                logger.warning("Ignoring malformed IR_STATE line: %r", line)
                return
            with self._rx_lock:
                self._ir_raw_level = level
            # Active-LOW sensor: LOW (0) means an object is present.
            self._dispatch_ir_state(self.ir_level_to_detected(level))
            return

        # Telemetry-health lines from the firmware. These deliberately do NOT
        # use the ERROR: prefix so they can never be consumed as a pending
        # command acknowledgement.
        if line == "HX711:NOT_READY":
            now_mono = time.monotonic()
            if now_mono - self._last_hw_status_log >= 15.0:
                self._last_hw_status_log = now_mono
                logger.warning(
                    "Firmware reports HX711:NOT_READY — sensor wiring/power "
                    "problem (DT=GPIO19, SCK=GPIO23)."
                )
            return

        if line.startswith("WEIGHT_ERROR:"):
            with self._rx_lock:
                self._weight_rejected += 1
                self._weight_last_reject = (line, "firmware_out_of_range")
            now_mono = time.monotonic()
            if now_mono - self._last_hw_status_log >= 15.0:
                self._last_hw_status_log = now_mono
                logger.warning("Firmware rejected a weight sample: %s", line)
            return

        if line.startswith("WEIGHT:"):
            status, value = parse_weight_telemetry(line)
            if status == "ok" and value is not None:
                with self._rx_lock:
                    self._weight_grams = value
                    self._weight_mono = time.monotonic()
                    self._weight_wall = time.time()
                    self._weight_seq += 1
                logger.debug("WEIGHT telemetry: %.1f g", value)
            else:
                with self._rx_lock:
                    self._weight_rejected += 1
                    self._weight_last_reject = (line, status)
                    last_log = self._last_reject_log
                    now_mono = time.monotonic()
                    if now_mono - last_log >= 10.0:
                        self._last_reject_log = now_mono
                        log_it = True
                    else:
                        log_it = False
                if log_it:
                    logger.warning(
                        "Rejected WEIGHT telemetry (%s): %r", status, line
                    )
            return

        # Command acknowledgements (only produced by the firmware in response
        # to a command — telemetry health uses HX711:/WEIGHT_ERROR: prefixes).
        if (
            line in ("ROUTE_COMPLETE", "TARE_COMPLETE", "PONG")
            or line.startswith(
                (
                    "ROUTE_COMPLETE:",
                    "POINTS_COMPLETE",
                    "CAL_COMPLETE:",
                    "CAL:",
                    "LCD_OK",
                    "LCD_ERROR",
                    "ERROR",
                    "ROUTE_ERROR",
                )
            )
        ):
            with self._rx_lock:
                if self._ack_pending:
                    self._ack_line = line
                    self._ack_event.set()
            return

        logger.debug("ESP32 line: %s", line)

    def get_latest_weight(self) -> Optional[Dict[str, Any]]:
        """Latest validated WEIGHT telemetry, or None if never received.

        Returns weight_grams, wall-clock timestamp, age_s, and a `fresh` flag
        computed against this controller's staleness threshold.
        """
        with self._rx_lock:
            if self._weight_mono is None or self._weight_grams is None:
                return None
            age_s = time.monotonic() - self._weight_mono
            return {
                "weight_grams": self._weight_grams,
                "timestamp": self._weight_wall,
                "age_s": round(age_s, 3),
                "fresh": age_s <= self.weight_stale_after_s,
                "seq": self._weight_seq,
                "rejected_count": self._weight_rejected,
            }

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def _await_ack(self, timeout: float) -> Optional[str]:
        """Waits up to `timeout` seconds for the pending command acknowledgement.

        Caller must hold self._command_lock and have prepared the ack slot
        (pending=True, event cleared) before writing to the port.
        """
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if self._ack_event.wait(timeout=min(0.1, remaining)):
                with self._rx_lock:
                    ack = self._ack_line
                    self._ack_pending = False
                    self._ack_line = None
                return ack
            self._ensure_reader()

    def _prepare_ack_slot(self) -> None:
        with self._rx_lock:
            self._ack_pending = True
            self._ack_line = None
            self._ack_event.clear()

    def is_connected(self) -> bool:
        return (
            self._connected
            and self.serial_connection is not None
            and self.serial_connection.is_open
        )

    @staticmethod
    def _route_ack_matches(ack: Optional[str], polymer_code: str, bin_id: str) -> bool:
        """True when an acknowledgement confirms THIS route command.

        Newer firmware echoes the request (``ROUTE_COMPLETE:<polymer>:<bin>``)
        so a stale acknowledgement from a previous route can never confirm a
        new one; bare ``ROUTE_COMPLETE`` is accepted for legacy firmware.
        """
        if not ack:
            return False
        if ack == "ROUTE_COMPLETE":
            return True
        parts = ack.split(":")
        if parts[0] == "ROUTE_COMPLETE" and len(parts) >= 3:
            return parts[1] == polymer_code and parts[2] == bin_id
        return False

    def send_route_command(
        self,
        polymer_code: str,
        category: str,
        bin_id: str,
    ) -> bool:
        logger.info(
            "ESP32 dispatch: mode=USB-Serial connected=%s port=%s baud=%s",
            self.is_connected(),
            self.port or "auto-detect",
            self.baudrate,
        )
        if not self.is_connected():
            self.last_route_failure = "ESP32 serial not connected"
            logger.error(
                "ESP32 is not connected (port=%s); route command NOT sent.",
                self.port,
            )
            return False

        # The firmware only accepts the three physical bin numbers. Resolve the
        # id here: an unsupported id is never written to the port (it would be
        # answered with ERROR:INVALID_BIN_ID and the item would be lost).
        resolved_bin_id = normalize_bin_id(bin_id)
        if resolved_bin_id is None:
            self.last_route_failure = (
                f"invalid bin id {bin_id!r} "
                f"(expected one of {', '.join(VALID_BIN_IDS)})"
            )
            logger.error(
                "Refusing to send a route command for %s: %s.",
                polymer_code,
                self.last_route_failure,
            )
            return False

        command = f"ROUTE:{polymer_code}:{resolved_bin_id}:{category}"

        with self._command_lock:
            try:
                self._ensure_reader()
                self.serial_connection.reset_input_buffer()
                self._prepare_ack_slot()

                self.serial_connection.write((command + "\n").encode("utf-8"))
                self.serial_connection.flush()
                logger.info("Sent ESP32 route command: %s", command)

                ack = self._await_ack(self.route_timeout)

                if self._route_ack_matches(ack, polymer_code, resolved_bin_id):
                    self.last_route_failure = None
                    logger.info(
                        "ESP32 acknowledged %s for %s -> %s "
                        "(servo completed and returned home).",
                        ack,
                        polymer_code,
                        resolved_bin_id,
                    )
                    return True

                if ack:
                    if ack.startswith("ROUTE_COMPLETE"):
                        # Echo present but for a different request: a stale or
                        # foreign acknowledgement — never a success for this one.
                        reason = f"stale/mismatched acknowledgement {ack!r}"
                    else:
                        reason = ack
                    self.last_route_failure = reason
                    logger.error(
                        "ESP32 reported route failure for %s -> %s: %s",
                        polymer_code,
                        resolved_bin_id,
                        reason,
                    )
                    return False

                self.last_route_failure = (
                    f"timeout after {self.route_timeout:.1f}s waiting for "
                    f"ROUTE_COMPLETE ({polymer_code} -> {resolved_bin_id})"
                )
                logger.error(
                    "Timed out after %.1fs waiting for ROUTE_COMPLETE for %s -> %s.",
                    self.route_timeout,
                    polymer_code,
                    resolved_bin_id,
                )
                return False

            except Exception as exc:
                self.last_route_failure = f"serial communication error: {exc}"
                logger.exception("ESP32 routing communication failed.")
                self._connected = False
                return False
            finally:
                with self._rx_lock:
                    self._ack_pending = False

    @staticmethod
    def _points_ack_matches(
        ack: Optional[str], earned_points: float, total_points: float
    ) -> bool:
        """True when an acknowledgement confirms THIS points push."""
        if not ack:
            return False
        parts = ack.strip().split(":")
        if parts[0] != "POINTS_COMPLETE" or len(parts) < 3:
            return False
        try:
            ack_earned = float(parts[1])
            ack_total = float(parts[2])
        except ValueError:
            return False
        return (
            abs(ack_earned - earned_points) < 0.01
            and abs(ack_total - total_points) < 0.01
        )

    def send_points(
        self, earned_points: float, total_points: float, timeout: float = 5.0
    ) -> bool:
        """Pushes the points counters to the firmware.

        The firmware answers with ``POINTS_COMPLETE:<earned>:<total>`` and
        keeps the counters; the LCD flow itself is driven by ``send_lcd_message``
        (the result page shows the earned points of the recorded transaction).
        The counters are only sent AFTER the transaction was persisted, so the
        device can never show points for a transaction that was not recorded.
        Returns False (with a clear log line) when the ESP32 is disconnected or
        the acknowledgement is missing/mismatched.
        """
        try:
            earned = round(float(earned_points), 2)
            total = round(float(total_points), 2)
        except (TypeError, ValueError):
            logger.error("Invalid points payload: %r / %r", earned_points, total_points)
            return False

        if not self.is_connected():
            logger.error("Cannot send points: ESP32 not connected (port=%s).", self.port)
            return False

        command = f"POINTS:{earned:.2f}:{total:.2f}"

        with self._command_lock:
            try:
                self._ensure_reader()
                self.serial_connection.reset_input_buffer()
                self._prepare_ack_slot()

                self.serial_connection.write((command + "\n").encode("utf-8"))
                self.serial_connection.flush()
                logger.info("Sent ESP32 points command: %s", command)

                ack = self._await_ack(timeout)

                if self._points_ack_matches(ack, earned, total):
                    self.last_points_failure = None
                    logger.info(
                        "ESP32 acknowledged points %s (total %s).", ack
                    )
                    return True

                if ack:
                    self.last_points_failure = ack
                    logger.error("ESP32 rejected the points push: %s", ack)
                    return False

                self.last_points_failure = (
                    f"timeout after {timeout:.1f}s waiting for POINTS_COMPLETE"
                )
                logger.error(
                    "Timed out after %.1fs waiting for POINTS_COMPLETE; the "
                    "display still shows the previous counters.",
                    timeout,
                )
                return False

            except Exception as exc:
                self.last_points_failure = f"serial communication error: {exc}"
                logger.exception("ESP32 points communication failed.")
                self._connected = False
                return False
            finally:
                with self._rx_lock:
                    self._ack_pending = False

    def send_lcd_message(
        self,
        state: str,
        *,
        weight_grams: Optional[float] = None,
        reward_rs: Optional[float] = None,
        points: Optional[float] = None,
        error_code: Optional[str] = None,
        timeout: float = 2.0,
    ) -> bool:
        """Drives the ESP32 LCD flow with the validated ``LCD:`` protocol.

        The host never sends free-form text: only IDLE / PROCESSING / RESULT
        (with the transaction's weight, reward and points) / ERROR (with a
        whitelisted reason). The firmware answers ``LCD_OK:<STATE>``; a
        missing or mismatched answer is reported as a failure.

        A display update must never disturb routing or weight telemetry, so
        the command is only queued when no route is being awaited (they share
        the command lock) and its timeout is short.
        """
        try:
            command = build_lcd_command(
                state,
                weight_grams=weight_grams,
                reward_rs=reward_rs,
                points=points,
                error_code=error_code,
            )
        except ValueError as exc:
            self.last_lcd_failure = str(exc)
            logger.error(
                "Refusing to send an invalid LCD command (%s); nothing was sent.",
                exc,
            )
            return False

        if not self.is_connected():
            self.last_lcd_failure = "ESP32 serial not connected"
            logger.debug("LCD update skipped: ESP32 not connected (port=%s).", self.port)
            return False

        with self._command_lock:
            try:
                self._ensure_reader()
                self._prepare_ack_slot()

                self.serial_connection.write((command + "\n").encode("utf-8"))
                self.serial_connection.flush()
                logger.info("Sent ESP32 LCD command: %s", command)

                ack = self._await_ack(timeout)
                parsed = parse_lcd_ack(ack) if ack else None

                if parsed is not None and parsed[0] and parsed[1] == state:
                    self.last_lcd_failure = None
                    logger.debug("ESP32 acknowledged LCD update %s.", ack)
                    return True

                if ack:
                    self.last_lcd_failure = ack
                    logger.warning("ESP32 rejected the LCD update: %s", ack)
                else:
                    self.last_lcd_failure = (
                        f"timeout after {timeout:.1f}s waiting for LCD_OK"
                    )
                    logger.warning(
                        "No LCD acknowledgement for %s within %.1fs; the "
                        "display keeps its previous state.",
                        command,
                        timeout,
                    )
                return False

            except Exception as exc:
                self.last_lcd_failure = f"serial communication error: {exc}"
                logger.exception("ESP32 LCD communication failed.")
                self._connected = False
                return False
            finally:
                with self._rx_lock:
                    self._ack_pending = False

    def send_tare(self, timeout: float = 20.0) -> bool:
        """Re-zeros the scale against the EMPTY platform.

        The operator must remove all items from the platform first. Requires
        firmware with the TARE command (returns False with a clear log line on
        older firmware, which replies 'ERROR: Unknown command').
        """
        self.last_tare_failure = None

        if not self.is_connected():
            logger.error("Cannot tare: ESP32 not connected (port=%s).", self.port)
            self.last_tare_failure = "NOT_CONNECTED"
            return False

        with self._command_lock:
            try:
                self._ensure_reader()
                self.serial_connection.reset_input_buffer()
                self._prepare_ack_slot()

                self.serial_connection.write(b"TARE\n")
                self.serial_connection.flush()
                logger.info("Sent ESP32 tare command (empty platform required).")

                ack = self._await_ack(timeout)

                if ack == "TARE_COMPLETE":
                    logger.info("ESP32 acknowledged TARE_COMPLETE; scale re-zeroed.")
                    self.last_tare_failure = None
                    return True

                if ack:
                    # Preserve the exact firmware reply (e.g.
                    # ERROR:HX711_NOT_READY / ERROR:TARE_UNSTABLE /
                    # ERROR:TARE_FAILED:<zero>) for the API/UI.
                    self.last_tare_failure = ack
                    logger.error("ESP32 tare failed: %s", ack)
                    return False

                self.last_tare_failure = "TIMEOUT"
                logger.error(
                    "Timed out after %.1fs waiting for TARE_COMPLETE. Does the "
                    "firmware support the TARE command? Reflash ~/PlasticSense-ESP32.",
                    timeout,
                )
                return False

            except Exception:
                logger.exception("ESP32 tare communication failed.")
                self.last_tare_failure = "COMMUNICATION_ERROR"
                self._connected = False
                return False
            finally:
                with self._rx_lock:
                    self._ack_pending = False

    def query_calibration(self, timeout: float = 3.0) -> Optional[float]:
        """Reads the active HX711 calibration factor (firmware ``CAL?``).

        Returns the factor, or None when the ESP32 is disconnected, the
        firmware does not support the command, or the response is invalid.
        """
        if not self.is_connected():
            logger.error("Cannot query calibration: ESP32 not connected.")
            return None

        with self._command_lock:
            try:
                self._ensure_reader()
                self.serial_connection.reset_input_buffer()
                self._prepare_ack_slot()

                self.serial_connection.write(b"CAL?\n")
                self.serial_connection.flush()
                logger.info("Sent ESP32 calibration query (CAL?).")

                ack = self._await_ack(timeout)
                if ack and ack.startswith("CAL:"):
                    try:
                        factor = float(ack.split(":", 1)[1])
                    except ValueError:
                        logger.error("Malformed calibration response: %r", ack)
                        return None
                    logger.info("ESP32 calibration factor: %.4f", factor)
                    return factor
                if ack:
                    logger.warning(
                        "Calibration query not acknowledged (%s) — firmware "
                        "may predate the CAL command; reflash ~/PlasticSense-ESP32.",
                        ack,
                    )
                else:
                    logger.warning(
                        "Timed out after %.1fs waiting for CAL? response.", timeout
                    )
                return None
            except Exception:
                logger.exception("ESP32 calibration query failed.")
                self._connected = False
                return None
            finally:
                with self._rx_lock:
                    self._ack_pending = False

    def send_calibration(self, factor: float, timeout: float = 5.0) -> bool:
        """Sets the HX711 calibration factor on the firmware (``CAL:<factor>``).

        The firmware persists the factor in NVS and applies it immediately.
        Returns False (with a clear log) on invalid input, old firmware, or
        no acknowledgement — never pretends the value was applied.
        """
        try:
            factor = float(factor)
        except (TypeError, ValueError):
            logger.error("Invalid calibration factor: %r", factor)
            return False
        if not math.isfinite(factor) or factor == 0.0:
            logger.error(
                "Refusing calibration factor %r: must be finite and non-zero.",
                factor,
            )
            return False

        if not self.is_connected():
            logger.error("Cannot set calibration: ESP32 not connected.")
            return False

        with self._command_lock:
            try:
                self._ensure_reader()
                self.serial_connection.reset_input_buffer()
                self._prepare_ack_slot()

                command = f"CAL:{factor:.4f}"
                self.serial_connection.write((command + "\n").encode("utf-8"))
                self.serial_connection.flush()
                logger.info("Sent ESP32 calibration command: %s", command)

                ack = self._await_ack(timeout)
                if ack and ack.startswith("CAL_COMPLETE:"):
                    logger.info(
                        "ESP32 acknowledged calibration factor %s.", ack
                    )
                    return True
                if ack:
                    logger.error("ESP32 rejected calibration: %s", ack)
                else:
                    logger.warning(
                        "Timed out after %.1fs waiting for CAL_COMPLETE — "
                        "firmware may predate the CAL command; reflash "
                        "~/PlasticSense-ESP32.",
                        timeout,
                    )
                return False
            except Exception:
                logger.exception("ESP32 calibration communication failed.")
                self._connected = False
                return False
            finally:
                with self._rx_lock:
                    self._ack_pending = False

    def get_status(self) -> Dict[str, Any]:
        connected = self.is_connected()
        return {
            "name": "ESP32 Microcontroller",
            "connected": connected,
            "status_text": "Connected" if connected else "Not Connected",
            "mode": "USB Serial" if connected else "Serial (not connected)",
            "port": self.port or "Auto-detect",
            "baudrate": self.baudrate,
            "details": (
                "USB serial active; route commands require ROUTE_COMPLETE ack"
                if connected
                else "ESP32 serial connection unavailable; routing will fail"
            ),
        }
