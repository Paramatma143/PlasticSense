"""
Abstract base classes for hardware providers in PlasticSense.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional


class WeightUnavailableError(RuntimeError):
    """Raised when no fresh, valid weight measurement is available.

    Providers must raise this instead of inventing, zeroing, or returning
    stale values. Callers (the intake pipeline) must treat it as a hard
    rejection: no transaction may be recorded without a trustworthy weight.
    """


@dataclass
class WeightReading:
    """Standardized weight reading structure."""
    weight_grams: float
    weight_kg: float
    is_mock: bool
    sensor_connected: bool
    unit: str = "g"
    timestamp: float = 0.0


class BaseWeightProvider(ABC):
    """Abstract base interface for scale / load cell weight acquisition."""

    @abstractmethod
    def get_weight(self, detected_polymer: Optional[str] = None) -> WeightReading:
        """Returns the current weight measurement in grams and kg.

        Implementations must raise WeightUnavailableError when no fresh valid
        measurement exists — never fabricate, zero-fill, or return stale data.
        """
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """Returns True only if physical sensor hardware is confirmed connected."""
        pass

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Returns hardware telemetry and diagnostic dictionary."""
        pass

    def snapshot(self) -> Dict[str, Any]:
        """Non-raising live weight state for API/UI consumption.

        Returns a dict with keys: available (bool), weight_grams (float|null),
        age_s (float|null), is_mock (bool), unit (str), status_text (str).
        """
        try:
            reading = self.get_weight()
        except WeightUnavailableError as exc:
            return {
                "available": False,
                "weight_grams": None,
                "age_s": None,
                "is_mock": False,
                "unit": "g",
                "status_text": str(exc),
            }
        except Exception as exc:  # pragma: no cover - defensive
            return {
                "available": False,
                "weight_grams": None,
                "age_s": None,
                "is_mock": False,
                "unit": "g",
                "status_text": f"Weight sensor error: {exc}",
            }

        age_s = max(0.0, time.time() - reading.timestamp) if reading.timestamp else None
        return {
            "available": True,
            "weight_grams": reading.weight_grams,
            "age_s": round(age_s, 2) if age_s is not None else None,
            "is_mock": reading.is_mock,
            "unit": reading.unit,
            "status_text": (
                f"Demo weight: {reading.weight_grams:.1f} g (simulated)"
                if reading.is_mock
                else f"{reading.weight_grams:.1f} g"
            ),
        }


class BaseESP32Interface(ABC):
    """Abstract base interface for ESP32 routing and bin actuator controller."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Returns True only if physical ESP32 UART/serial connection is active."""
        pass

    @abstractmethod
    def send_route_command(self, polymer_code: str, category: str, bin_id: str) -> bool:
        """Sends routing command to physical actuator / servo mechanism."""
        pass

    def send_points(self, earned_points: float, total_points: float) -> bool:
        """Pushes the points counters to the device display.

        Optional capability: controllers without a display return False so the
        caller can report "not supported" instead of pretending it worked.
        """
        return False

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
        """Updates the device LCD flow (optional capability).

        ``state`` is one of IDLE, PROCESSING, RESULT, ERROR; see
        ``plasticsense.hardware.lcd`` for the validated protocol. Controllers
        without a display return False.
        """
        return False

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Returns connection and telemetry status for ESP32."""
        pass
