"""
Hardware abstraction layer for PlasticSense.
Includes interfaces and mock providers for load cell (HX711) and ESP32 serial routing.
"""

from plasticsense.hardware.base import BaseWeightProvider, BaseESP32Interface
from plasticsense.hardware.weight_provider import WeightReading, MockWeightProvider, HX711LoadCellProvider
from plasticsense.hardware.esp32_interface import MockESP32Controller, ESP32SerialController
from plasticsense.hardware.manager import HardwareManager

__all__ = [
    "BaseWeightProvider",
    "BaseESP32Interface",
    "WeightReading",
    "MockWeightProvider",
    "HX711LoadCellProvider",
    "MockESP32Controller",
    "ESP32SerialController",
    "HardwareManager",
]
