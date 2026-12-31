"""
Unit tests for PlasticSense Hardware Abstraction and Providers.
"""

from __future__ import annotations

import pytest
from plasticsense.hardware.base import BaseESP32Interface, BaseWeightProvider, WeightReading
from plasticsense.hardware.esp32_interface import ESP32SerialController, MockESP32Controller
from plasticsense.hardware.manager import HardwareManager
from plasticsense.hardware.weight_provider import HX711LoadCellProvider, MockWeightProvider


def test_mock_weight_provider_honest_connection():
    """Ensures MockWeightProvider explicitly reports disconnected (never fakes connected)."""
    provider = MockWeightProvider(seed=42)
    assert not provider.is_connected(), "MockWeightProvider must report is_connected() as False"

    status = provider.get_status()
    assert status["connected"] is False
    assert status["is_mock"] is True
    assert "Mock" in status["status_text"] or "Not Connected" in status["status_text"]


def test_mock_weight_provider_readings():
    """Verifies that MockWeightProvider returns realistic weight ranges for all polymers."""
    provider = MockWeightProvider(seed=123)
    polymers = ["PET", "HDPE", "PVC", "LDPE", "PP", "PS"]

    for poly in polymers:
        reading = provider.get_weight(detected_polymer=poly)
        assert isinstance(reading, WeightReading)
        assert reading.is_mock is True
        assert reading.sensor_connected is False
        assert reading.weight_grams > 0.0
        assert reading.weight_kg == pytest.approx(reading.weight_grams / 1000.0, rel=1e-3)


def test_hx711_load_cell_provider_interface():
    """Verifies HX711LoadCellProvider interface behavior when hardware is unattached."""
    hx = HX711LoadCellProvider(serial_port="/dev/nonexistent_scale")
    assert not hx.is_connected()

    status = hx.get_status()
    assert status["connected"] is False
    assert "Not Connected" in status["status_text"]

    with pytest.raises(ConnectionError):
        hx.get_weight("PET")


def test_mock_esp32_controller():
    """Ensures MockESP32Controller reports disconnected and logs commands."""
    esp = MockESP32Controller()
    assert not esp.is_connected()

    success = esp.send_route_command("PET", "Mechanical", "2")
    assert success is True
    assert len(esp.command_log) == 1
    assert esp.command_log[0]["polymer"] == "PET"
    assert esp.command_log[0]["command_string"] == "ROUTE:PET:2:Mechanical"

    status = esp.get_status()
    assert status["connected"] is False


def test_esp32_serial_controller_interface():
    """Verifies ESP32SerialController gracefully detects lack of serial hardware."""
    esp_serial = ESP32SerialController(port="/dev/nonexistent_uart")
    assert not esp_serial.is_connected()
    assert not esp_serial.send_route_command("HDPE", "Mechanical", "2")

    status = esp_serial.get_status()
    assert status["connected"] is False


def test_hardware_manager():
    """Verifies aggregate system status telemetry reporting."""
    mgr = HardwareManager()
    all_status = mgr.get_all_status()

    assert "camera" in all_status
    assert "yolo11s" in all_status
    assert "load_cell" in all_status
    assert "esp32" in all_status

    # Subsystem contracts
    assert all_status["load_cell"]["status"] == "Not Connected"
    assert all_status["esp32"]["status"] == "Not Connected"
    assert all_status["yolo11s"]["ready"] is True
