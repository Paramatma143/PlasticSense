"""
Hardware and Subsystem Status Manager for PlasticSense.

Monitors and reports health for:
- Camera: Connected / Disconnected
- YOLO11s: Ready / Error
- Load Cell (HX711): Not Connected / Connected
- ESP32: Not Connected / Connected
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import torch

from plasticsense.config import WEIGHTS_PATH
from plasticsense.hardware.base import BaseESP32Interface, BaseWeightProvider
from plasticsense.hardware.esp32_interface import MockESP32Controller
from plasticsense.hardware.weight_provider import MockWeightProvider

logger = logging.getLogger("plasticsense.hardware_manager")


class HardwareManager:
    """
    Centralized health aggregator across ML models, video feeds, and hardware controllers.
    """

    def __init__(
        self,
        weight_provider: Optional[BaseWeightProvider] = None,
        esp32_controller: Optional[BaseESP32Interface] = None,
        camera_source: int = 0,
        weights_path: Optional[Path] = None,
        camera_service: Optional[Any] = None,
    ) -> None:
        self.weight_provider = weight_provider or MockWeightProvider()
        self.esp32_controller = esp32_controller or MockESP32Controller()
        self.camera_source = camera_source
        self.weights_path = Path(weights_path) if weights_path else WEIGHTS_PATH
        self.camera_service = camera_service

    def check_camera_status(self) -> Dict[str, Any]:
        """Reports camera health from the live stream service when available.

        Probing by opening a second VideoCapture handle is wrong while the
        stream service owns the device (V4L2 devices typically reject a second
        open, reporting a healthy camera as 'Disconnected'), so the service's
        actual stream state is authoritative.
        """
        svc = self.camera_service
        if svc is not None:
            from plasticsense.services.camera import STREAM_CAMERA_UNAVAILABLE

            state = svc.get_stream_state()
            running = bool(getattr(svc, "is_running", False))
            if running and state != STREAM_CAMERA_UNAVAILABLE:
                return {
                    "status": "Connected",
                    "connected": True,
                    "badge_class": "badge-success",
                    "source": self.camera_source,
                    "details": f"Live stream active (state: {state})",
                }
            if running:
                return {
                    "status": "Unavailable",
                    "connected": False,
                    "badge_class": "badge-danger",
                    "source": self.camera_source,
                    "details": "Camera open but not delivering frames",
                }
            return {
                "status": "Disconnected",
                "connected": False,
                "badge_class": "badge-danger",
                "source": self.camera_source,
                "details": "Camera stream not running",
            }

        try:
            cap = cv2.VideoCapture(self.camera_source)
            if cap.isOpened():
                ret, _ = cap.read()
                cap.release()
                if ret:
                    return {
                        "status": "Connected",
                        "connected": True,
                        "badge_class": "badge-success",
                        "source": self.camera_source,
                        "details": f"Camera device {self.camera_source} operational",
                    }
            if cap.isOpened():
                cap.release()
        except Exception as e:
            logger.debug("Camera probe exception: %s", e)

        return {
            "status": "Disconnected",
            "connected": False,
            "badge_class": "badge-danger",
            "source": self.camera_source,
            "details": "No camera feed detected (Demo mode available)",
        }

    def check_model_status(self) -> Dict[str, Any]:
        """Checks YOLO11s model weights and accelerator availability."""
        weights_exist = self.weights_path.exists()
        device_name = "CPU"
        if torch.cuda.is_available():
            device_name = f"CUDA ({torch.cuda.get_device_name(0)})"

        if weights_exist:
            return {
                "status": "Ready",
                "ready": True,
                "badge_class": "badge-success",
                "model_name": "YOLO11s PlasticSense",
                "weights_path": str(self.weights_path),
                "device": device_name,
                "details": f"YOLO11s initialized on {device_name}",
            }
        else:
            return {
                "status": "Error",
                "ready": False,
                "badge_class": "badge-danger",
                "model_name": "YOLO11s PlasticSense",
                "weights_path": str(self.weights_path),
                "device": device_name,
                "details": f"Weights file not found at {self.weights_path}",
            }

    def check_load_cell_status(self) -> Dict[str, Any]:
        """Returns Load Cell connection status (Not Connected in mock mode)."""
        is_conn = self.weight_provider.is_connected()
        status_text = "Connected" if is_conn else "Not Connected"
        badge_class = "badge-success" if is_conn else "badge-warning"
        
        status_info = self.weight_provider.get_status()
        return {
            "status": status_text,
            "connected": is_conn,
            "badge_class": badge_class,
            "name": "Load Cell (HX711)",
            "details": status_info.get("details", "HX711 24-bit ADC not connected"),
            "mode": status_info.get("mode", "Mock Provider Active"),
        }

    def check_esp32_status(self) -> Dict[str, Any]:
        """Returns ESP32 connection status (Not Connected in mock mode)."""
        is_conn = self.esp32_controller.is_connected()
        status_text = "Connected" if is_conn else "Not Connected"
        badge_class = "badge-success" if is_conn else "badge-warning"

        status_info = self.esp32_controller.get_status()
        return {
            "status": status_text,
            "connected": is_conn,
            "badge_class": badge_class,
            "name": "ESP32 Controller",
            "details": status_info.get("details", "USB-UART Serial not connected"),
            "mode": status_info.get("mode", "Virtual Routing Active"),
        }

    def get_all_status(self) -> Dict[str, Any]:
        """Returns comprehensive diagnostic dictionary for all 4 subsystems."""
        camera = self.check_camera_status()
        model = self.check_model_status()
        load_cell = self.check_load_cell_status()
        esp32 = self.check_esp32_status()

        # Overall health summary
        all_ready = model["ready"]

        return {
            "overall_status": "Operational" if all_ready else "Degraded",
            "overall_badge": "badge-success" if all_ready else "badge-danger",
            "camera": camera,
            "yolo11s": model,
            "load_cell": load_cell,
            "esp32": esp32,
        }
