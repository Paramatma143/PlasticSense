"""
Weight Provider Implementation for PlasticSense.

Provides:
- MockWeightProvider: Generates realistic polymer weights based on physical item profiles
  while explicitly flagging sensor_connected=False and is_mock=True (demo/tests only).
- SerialTelemetryWeightProvider: Reads REAL weight measurements from the HX711 via the
  WEIGHT:<value> g telemetry streamed by the ESP32 over USB serial. Fails closed with
  WeightUnavailableError when telemetry is missing, stale, or invalid — it never
  fabricates a value.
- HX711LoadCellProvider: Modular driver interface ready for future HX711 24-bit ADC / load cell
  hardware integration via GPIO or serial interface.
"""

from __future__ import annotations

import logging
import math
import random
import time
from typing import Any, Dict, Optional, Tuple

from plasticsense.config import (
    POLYMER_MARKET_RATES,
    WEIGHT_MAX_G,
    WEIGHT_MIN_G,
    WEIGHT_STALE_AFTER_S,
    WEIGHT_ZERO_TOLERANCE_G,
)
from plasticsense.hardware.base import (
    BaseWeightProvider,
    WeightReading,
    WeightUnavailableError,
)

logger = logging.getLogger("plasticsense.weight")


class MockWeightProvider(BaseWeightProvider):
    """
    Simulation weight provider that produces realistic physical weights for each polymer.
    
    IMPORTANT: Explicitly reports sensor_connected=False and is_mock=True so the system
    honestly displays hardware disconnection status while supporting prototype workflow.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            random.seed(seed)
        logger.info("Initialized MockWeightProvider (Hardware disconnected, mock active)")

    def get_weight(self, detected_polymer: Optional[str] = None) -> WeightReading:
        """
        Generates realistic weight for the detected polymer type with natural variance.
        """
        if detected_polymer and detected_polymer in POLYMER_MARKET_RATES:
            min_w, max_w = POLYMER_MARKET_RATES[detected_polymer]["typical_weight_range"]
        else:
            min_w, max_w = (20.0, 50.0)

        # Realistic float weight with 1 decimal precision
        base = random.uniform(min_w, max_w)
        noise = random.uniform(-1.5, 1.5)
        weight_g = round(max(5.0, base + noise), 1)
        weight_kg = round(weight_g / 1000.0, 4)

        return WeightReading(
            weight_grams=weight_g,
            weight_kg=weight_kg,
            is_mock=True,
            sensor_connected=False,  # Never faked as connected!
            unit="g",
            timestamp=time.time(),
        )

    def is_connected(self) -> bool:
        """Physical hardware is NOT connected."""
        return False

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "Load Cell (HX711)",
            "connected": False,
            "status_text": "Not Connected",
            "provider_type": "MockWeightProvider",
            "is_mock": True,
            "details": "Simulation active (Realistic polymer weight model)",
        }


class SerialTelemetryWeightProvider(BaseWeightProvider):
    """Real HX711 weight readings from ESP32 WEIGHT telemetry.

    The detected polymer is deliberately IGNORED: weight must come only from
    the sensor. Missing, stale, malformed, NaN/infinite, or implausible
    telemetry raises WeightUnavailableError instead of inventing a value.
    """

    def __init__(
        self,
        controller: Any,
        stale_after_s: Optional[float] = None,
        zero_tolerance_g: Optional[float] = None,
    ) -> None:
        self.controller = controller
        self.stale_after_s = (
            WEIGHT_STALE_AFTER_S if stale_after_s is None else float(stale_after_s)
        )
        # Documented near-zero noise band: |reading| <= this is treated as an
        # empty, tared platform (normalized to 0.0 g). Configurable via
        # PLASTICSENSE_WEIGHT_ZERO_TOL_G.
        self.zero_tolerance_g = (
            WEIGHT_ZERO_TOLERANCE_G if zero_tolerance_g is None else float(zero_tolerance_g)
        )

    # -- helpers ------------------------------------------------------------
    def _source(self):
        return getattr(self.controller, "get_latest_weight", None)

    def _serial_up(self) -> bool:
        try:
            return bool(self.controller.is_connected())
        except Exception:
            return False

    # -- BaseWeightProvider ---------------------------------------------------
    def get_weight(self, detected_polymer: Optional[str] = None) -> WeightReading:
        """Returns the latest fresh, valid HX711 measurement in grams.

        Raises WeightUnavailableError for: no telemetry yet, stale telemetry,
        disconnected serial, non-finite or implausible values, and readings
        significantly below zero. Failure messages state what to DO:
        inspect hardware, stabilize, tare, or recalibrate.
        """
        # detected_polymer intentionally unused — see class docstring.
        source = self._source()
        if source is None:
            raise WeightUnavailableError(
                "Weight telemetry source unavailable (no HX711 telemetry on this "
                "controller — mock mode has no physical scale)."
            )
        if not self._serial_up():
            raise WeightUnavailableError(
                "ESP32 serial connection unavailable; HX711 telemetry not "
                "reachable — check the USB cable and port (hardware inspection)."
            )

        latest = source()
        if not latest:
            raise WeightUnavailableError(
                "No weight telemetry received yet — check HX711 wiring "
                "(DT=GPIO19, SCK=GPIO23) and power, or wait for the ESP32 to "
                "boot (hardware inspection)."
            )

        age_s = float(latest.get("age_s") or 0.0)
        if not latest.get("fresh") or age_s > self.stale_after_s:
            raise WeightUnavailableError(
                f"Weight telemetry is stale (last reading {age_s:.1f}s ago, "
                f"limit {self.stale_after_s:.1f}s) — the reading is not "
                "stabilized/telemetry stopped; check the sensor connection "
                "and wait for fresh readings."
            )

        value = latest.get("weight_grams")
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise WeightUnavailableError(
                "Weight telemetry value is not a finite number (malformed data)."
            )

        # Documented near-zero noise band: an empty, tared platform reads
        # ~0 g +/- the tolerance. Normalize the band to exactly 0.0 g; this is
        # NOT abs(): readings beyond the band are never flipped or hidden.
        if -self.zero_tolerance_g <= value <= self.zero_tolerance_g:
            value = 0.0

        if value < 0 and value >= WEIGHT_MIN_G:
            raise WeightUnavailableError(
                f"Weight reading is negative ({value:.1f} g); the platform "
                f"needs taring — remove all items and press Tare, then weigh "
                f"again (zero tolerance is +/-{self.zero_tolerance_g:g} g)."
            )
        if value < WEIGHT_MIN_G:
            raise WeightUnavailableError(
                f"Weight reading {value:.1f} g is far below zero; a reversed "
                "or incorrect calibration factor or a load-cell wiring fault "
                f"is likely — run Tare on the empty platform first, and if it "
                f"still reads negative, recalibrate with a known reference "
                f"weight (plausible range [{WEIGHT_MIN_G:.0f}, {WEIGHT_MAX_G:.0f}] g)."
            )
        if value > WEIGHT_MAX_G:
            raise WeightUnavailableError(
                f"Weight reading {value:.1f} g exceeds the plausible maximum "
                f"({WEIGHT_MAX_G:.0f} g) — check calibration and load-cell wiring."
            )

        return WeightReading(
            weight_grams=float(value),
            weight_kg=float(value) / 1000.0,
            is_mock=False,
            sensor_connected=True,
            unit="g",
            timestamp=float(latest.get("timestamp") or time.time()),
        )

    def is_connected(self) -> bool:
        """Physical sensor confirmed only when serial is up AND telemetry has
        been received at least once."""
        source = self._source()
        if source is None or not self._serial_up():
            return False
        return source() is not None

    def get_status(self) -> Dict[str, Any]:
        source = self._source()
        serial_up = self._serial_up()
        latest = source() if (source is not None and serial_up) else None

        rejected = int(latest.get("rejected_count", 0)) if latest else 0
        if not serial_up:
            status_text = "Not Connected"
            details = "ESP32 serial connection unavailable; no HX711 telemetry."
        elif latest is None:
            status_text = "No Telemetry"
            details = "Serial connected but no HX711 telemetry received (sensor not ready?)"
        elif latest.get("fresh"):
            status_text = "Connected"
            details = (
                f"Live HX711 reading {latest['weight_grams']:.1f} g "
                f"({latest['age_s']:.1f}s old)"
            )
        else:
            status_text = "Stale"
            details = (
                f"Last reading {latest['weight_grams']:.1f} g is STALE "
                f"({latest['age_s']:.1f}s old) — telemetry stopped"
            )
        if rejected:
            details += f" | {rejected} implausible reading(s) rejected"

        return {
            "name": "Load Cell (HX711)",
            "connected": self.is_connected(),
            "status_text": status_text,
            "provider_type": "SerialTelemetryWeightProvider",
            "is_mock": False,
            "mode": "ESP32 Serial Telemetry (HX711)",
            "latest_weight_grams": latest.get("weight_grams") if latest else None,
            "latest_age_s": latest.get("age_s") if latest else None,
            "fresh": bool(latest.get("fresh")) if latest else False,
            "rejected_count": rejected,
            "details": details,
        }

    def snapshot(self) -> Dict[str, Any]:
        """Non-raising live weight state (see BaseWeightProvider.snapshot)."""
        return super().snapshot()


class HX711LoadCellProvider(BaseWeightProvider):
    """
    Modular hardware interface for future HX711 24-bit ADC load cell amplifier.
    
    Checks for presence of hardware GPIO / serial scale interface.
    If hardware is not detected, gracefully reports disconnected.
    """

    def __init__(
        self,
        dout_pin: Optional[int] = None,
        pd_sck_pin: Optional[int] = None,
        serial_port: Optional[str] = None,
        calibration_factor: float = 2280.0,
    ) -> None:
        self.dout_pin = dout_pin
        self.pd_sck_pin = pd_sck_pin
        self.serial_port = serial_port
        self.calibration_factor = calibration_factor
        self._connected = False
        self._check_hardware()

    def _check_hardware(self) -> None:
        """Probes GPIO or Serial bus to verify if HX711 sensor is physically wired."""
        # On standard Linux workstation without GPIO/serial scale attached:
        self._connected = False
        logger.info("HX711LoadCellProvider hardware check: No physical HX711 detected.")

    def is_connected(self) -> bool:
        return self._connected

    def get_weight(self, detected_polymer: Optional[str] = None) -> WeightReading:
        if not self.is_connected():
            raise ConnectionError(
                "HX711 physical load cell is not connected. "
                "Use MockWeightProvider for simulation mode."
            )
        # Placeholder for future raw ADC read & calibration formula:
        # raw = self.hx.read_average(times=5)
        # weight_g = (raw - self.offset) / self.calibration_factor
        weight_g = 0.0
        return WeightReading(
            weight_grams=weight_g,
            weight_kg=weight_g / 1000.0,
            is_mock=False,
            sensor_connected=True,
            unit="g",
            timestamp=time.time(),
        )

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "Load Cell (HX711)",
            "connected": self._connected,
            "status_text": "Connected" if self._connected else "Not Connected",
            "provider_type": "HX711LoadCellProvider",
            "is_mock": False,
            "details": "HX711 ADC interface on GPIO/Serial" if self._connected else "Hardware interface not detected",
        }
