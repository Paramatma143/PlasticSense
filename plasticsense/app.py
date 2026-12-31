"""
FastAPI Web Server & REST API for PlasticSense Admin Dashboard.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from plasticsense.config import (
    DEFAULT_CAMERA_SOURCE,
    DEFAULT_CONF_THRESHOLD,
    DEMO_IMAGES_DIR,
    ESP32_BAUDRATE,
    ESP32_MODE,
    ESP32_SERIAL_PORT,
    STATIC_DIR,
    TEMPLATES_DIR,
    WEIGHT_MODE,
    WEIGHTS_PATH,
)
from plasticsense.hardware.base import BaseESP32Interface, BaseWeightProvider
from plasticsense.hardware.manager import HardwareManager
from plasticsense.hardware.weight_provider import (
    MockWeightProvider,
    SerialTelemetryWeightProvider,
)
from plasticsense.portal.routes import create_portal_router
from plasticsense.services.camera import CameraStreamService
from plasticsense.services.customer_rewards import CustomerRewardsService
from plasticsense.services.pipeline import IntakePipelineService
from plasticsense.storage.db import StorageManager
from plasticsense.hardware.esp32_interface import ESP32SerialController, MockESP32Controller
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("plasticsense.server")


# Pydantic Request Models at module level
class ConfidenceUpdate(BaseModel):
    confidence: float


class SampleImageSelect(BaseModel):
    image_name: str


class IntakeRequest(BaseModel):
    """Optional intake body: frame_id associates the action with the exact
    live-detection frame the user confirmed in the UI."""
    frame_id: Optional[int] = None


class CalibrationRequest(BaseModel):
    """New HX711 calibration factor, established from a known reference mass."""
    factor: float



def create_app(
    weights_path: Optional[Path] = None,
    camera_source: int = DEFAULT_CAMERA_SOURCE,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    db_path: Optional[Path] = None,
    start_services: bool = True,
) -> FastAPI:
    """Application factory for PlasticSense."""

    intake_lock = threading.Lock()


    # Initialize subsystems before app startup
    
    # Initialize subsystems before app startup
    storage = StorageManager(db_path=db_path)
    customer_rewards = CustomerRewardsService(db_path=storage.db_path)

    camera_service = CameraStreamService(
        weights_path=weights_path or WEIGHTS_PATH,
        source=camera_source,
        conf_threshold=conf_threshold,
        auto_start=False,
    )

    # ESP32 actuator controller. "serial" (default) talks to the physical
    # ESP32 over USB; "mock" must be explicitly configured (used by tests) and
    # is always reported honestly as simulated actuation.
    if ESP32_MODE == "mock":
        logger.warning(
            "ESP32_MODE=mock: actuation is SIMULATED only; no physical servo movement."
        )
        esp32_controller: BaseESP32Interface = MockESP32Controller()
    else:
        esp32_controller = ESP32SerialController(
            port=ESP32_SERIAL_PORT,
            baudrate=ESP32_BAUDRATE,
        )

    # Weight source. "serial" reads REAL HX711 telemetry from the ESP32 link
    # and fails closed when readings are missing/stale; "mock" fabricates demo
    # values and is only used when explicitly enabled (PLASTICSENSE_WEIGHT_MODE
    # or PLASTICSENSE_ESP32_MODE=mock for automated tests).
    use_mock_weight = WEIGHT_MODE == "mock" or (
        WEIGHT_MODE != "serial" and ESP32_MODE == "mock"
    )
    if use_mock_weight:
        weight_provider: BaseWeightProvider = MockWeightProvider()
        logger.warning(
            "Weight mode: MOCK — demo weights are SIMULATED and flagged "
            "(is_mock=True); no hardware measurement is claimed."
        )
    else:
        weight_provider = SerialTelemetryWeightProvider(esp32_controller)
        logger.info(
            "Weight mode: SERIAL — reading HX711 telemetry from the ESP32 link; "
            "intake will refuse to record without a fresh measurement."
        )

    hardware_manager = HardwareManager(
        weight_provider=weight_provider,
        esp32_controller=esp32_controller,
        camera_source=camera_source,
        weights_path=weights_path or WEIGHTS_PATH,
        camera_service=camera_service,
    )

    pipeline_service = IntakePipelineService(
        camera_service=camera_service,
        storage_manager=storage,
        weight_provider=weight_provider,
        esp32_controller=esp32_controller,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_services:
            logger.info("PlasticSense server startup: starting camera stream...")
            camera_service.start()
            # Establish (or explicitly fail) the ESP32 serial connection once at
            # startup so the port is owned here and firmware boot/reset triggered
            # by the open completes long before the first intake request.
            connect = getattr(esp32_controller, "connect", None)
            if callable(connect):
                connected = connect()
                if not connected:
                    logger.warning(
                        "ESP32 not connected at startup (%s). Intake requests will "
                        "fail until the device is available.",
                        esp32_controller.get_status().get("port"),
                    )
        else:
            logger.info("Hardware startup skipped (start_services=False).")
        yield
        if start_services:
            logger.info("Shutting down PlasticSense camera services...")
            camera_service.close()
            close = getattr(esp32_controller, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.exception("ESP32 close failed during shutdown.")


    app = FastAPI(
        title="PlasticSense Admin Portal",
        description="AI-Based Plastic Polymer Identification & Recycling Decision System",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount static assets & templates
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    # Attach state to app
    app.state.storage = storage
    app.state.customer_rewards = customer_rewards
    app.state.camera_service = camera_service
    app.state.hardware_manager = hardware_manager
    app.state.pipeline_service = pipeline_service
    app.include_router(create_portal_router(customer_rewards, templates))

    def _with_customer_reward(result: Any) -> JSONResponse:
        """Attach a wallet credit only after the existing pipeline finishes.

        The pipeline result is the authority for detection, weight and routing.
        A failure here never changes that result and never moves hardware.
        """
        payload = result.to_dict()
        payload["customer_reward"] = None
        try:
            outcome = customer_rewards.attribute_successful_intake(payload)
            payload["customer_reward"] = outcome.get("customer_reward")
            if outcome.get("reason"):
                payload["customer_reward_skipped"] = outcome["reason"]
        except Exception:
            logger.exception(
                "Customer reward attribution failed. The intake result was kept."
            )
            payload["customer_reward"] = None
            payload["customer_reward_skipped"] = "attribution_error"
        return JSONResponse(content=payload)

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        """Serves the main Admin Dashboard UI."""
        return templates.TemplateResponse(request=request, name="index.html")

    @app.get("/video_feed")
    def video_feed():
        """MJPEG video stream endpoint for real-time camera display."""
        return StreamingResponse(
            camera_service.generate_mjpeg_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/status")
    def get_system_status():
        """Returns live hardware & subsystem status (Camera, YOLO11s, Load Cell, ESP32)."""
        return JSONResponse(content=hardware_manager.get_all_status())

    @app.get("/api/dashboard")
    def get_dashboard_data():
        """
        Returns full aggregated dashboard telemetry derived strictly from recorded transactions:
        - Today's metrics (Plastic collected today, Total reward, Mechanical amount, Chemical amount)
        - 3 Charts data (Polymer distribution, Mech vs Chem, 7-day trend)
        - Recent processing history
        - System status
        """
        summary = storage.get_today_summary()
        polymer_dist = storage.get_polymer_distribution()
        category_dist = storage.get_category_distribution()
        trend_7day = storage.get_seven_day_trend()
        history = storage.get_recent_history(limit=15)
        status = hardware_manager.get_all_status()
        total_records = storage.count_records()

        return JSONResponse(content={
            "summary": summary,
            "charts": {
                "polymer_distribution": polymer_dist,
                "category_distribution": category_dist,
                "seven_day_trend": trend_7day,
            },
            "history": history,
            "status": status,
            "total_records": total_records,
        })

    @app.get("/api/live-detection")
    def get_live_detection():
        """
        Lightweight endpoint for modal live optical detection status without full dashboard recomputation.
        """
        _, _, decision = camera_service.get_current_frame_and_decision()
        camera_state = camera_service.get_stream_state()
        # Live weight state: {available, weight_grams, age_s, is_mock, ...}.
        # Never raises; missing/stale telemetry reports available=false/null.
        weight_state = weight_provider.snapshot()
        if decision:
            payload = decision.to_dict()
            payload["camera_state"] = camera_state
            payload["weight"] = weight_state
            return JSONResponse(content=payload)
        return JSONResponse(content={
            "is_valid": False,
            "primary_material": None,
            "primary_confidence": 0.0,
            "status": "INVALID / UNKNOWN",
            "camera_state": camera_state,
            "weight": weight_state,
        })

    @app.get("/api/history")
    def get_history(limit: int = 20):
        """Returns recent processing history records."""
        records = storage.get_recent_history(limit=limit)
        return JSONResponse(content={"history": records, "total": len(records)})

    @app.post("/api/intake/process")
    def process_item(payload: Optional[IntakeRequest] = None):
        frame_id = payload.frame_id if payload else None
        logger.info("Intake request received (frame_id=%s)", frame_id)
        if not intake_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409,
                detail="An intake transaction is already in progress.",
            )

        try:
            try:
                result = pipeline_service.process_current_item(frame_id=frame_id)
                logger.info(
                    "Intake request finished: success=%s status_message=%r error=%r",
                    result.success,
                    result.status_message,
                    result.error,
                )
                return _with_customer_reward(result)
            except RuntimeError as exc:
                logger.error("Intake request failed: %s", exc)
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            intake_lock.release()

    @app.get("/api/sample-images")
    def list_sample_images():
        """Returns available sample test images for offline/demonstration testing."""
        images = []
        if DEMO_IMAGES_DIR.exists():
            for p in sorted(DEMO_IMAGES_DIR.glob("*.jpg"))[:20]:
                images.append({"name": p.name, "path": str(p)})
        return JSONResponse(content={"images": images, "count": len(images)})

    @app.post("/api/intake/select-sample")
    def select_sample(payload: SampleImageSelect):
        """Sets a specific test image as the current camera input stream."""
        target_path = DEMO_IMAGES_DIR / payload.image_name
        if not target_path.exists():
            raise HTTPException(status_code=404, detail="Sample image not found")
        success = camera_service.set_sample_image(target_path)
        return JSONResponse(content={"success": success, "image": payload.image_name})

    @app.post("/api/intake/toggle-camera")
    def toggle_camera_mode(use_sample: bool = False):
        """Switches between live physical webcam and sample image mode."""
        camera_service.set_sample_mode(use_sample)
        return JSONResponse(content={"sample_mode": use_sample})

   
    @app.post("/api/intake/upload")
    async def upload_and_process(file: UploadFile = File(...)):
        """Uploads an image file and processes it as a single plastic waste item."""
        if not intake_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409,
                detail="An intake transaction is already in progress.",
            )

        try:
            contents = await file.read()
            import cv2
            import numpy as np

            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is None:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid image file format",
                )

            try:
                result = pipeline_service.process_current_item(override_frame=img)
                return _with_customer_reward(result)
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            intake_lock.release()


    @app.post("/api/settings/confidence")
    def update_confidence(payload: ConfidenceUpdate):
        """Dynamically updates detector confidence threshold."""
        conf = max(0.05, min(0.95, float(payload.confidence)))
        camera_service.set_confidence(conf)
        return JSONResponse(content={"confidence": conf, "status": "updated"})

    @app.post("/api/weight/tare")
    def tare_scale():
        """Re-zeros the load cell against the EMPTY platform.

        Remove all items from the scale first, then POST. Uses the firmware
        TARE command over the existing serial link; unavailable in mock mode.
        """
        if not intake_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409,
                detail="An intake transaction is in progress; retry tare afterwards.",
            )
        try:
            send_tare = getattr(esp32_controller, "send_tare", None)
            if not callable(send_tare):
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Tare requires the physical ESP32 serial controller. "
                        "Mock mode has no scale to re-zero."
                    ),
                )
            if not esp32_controller.is_connected():
                raise HTTPException(
                    status_code=503,
                    detail="ESP32 serial not connected; cannot tare.",
                )
            if not send_tare():
                raise HTTPException(
                    status_code=502,
                    detail=(
                        "Tare failed — no TARE_COMPLETE acknowledgement. Check that "
                        "the platform is empty, the HX711 is ready, and the firmware "
                        "supports the TARE command (reflash ~/PlasticSense-ESP32)."
                    ),
                )
            return JSONResponse(content={
                "status": "tared",
                "message": "Scale re-zeroed against the empty platform "
                           "(stable zero verified by the firmware).",
                "weight": weight_provider.snapshot(),
            })
        finally:
            intake_lock.release()

    @app.get("/api/weight/calibration")
    def get_calibration():
        """Current HX711 calibration factor as reported by the firmware."""
        query = getattr(esp32_controller, "query_calibration", None)
        if not callable(query):
            raise HTTPException(
                status_code=503,
                detail=(
                    "Mock mode has no scale to calibrate — calibration "
                    "requires the physical ESP32 serial controller."
                ),
            )
        if not esp32_controller.is_connected():
            raise HTTPException(
                status_code=503,
                detail="ESP32 serial not connected; cannot read calibration.",
            )
        factor = query()
        if factor is None:
            raise HTTPException(
                status_code=502,
                detail=(
                    "No calibration response from the firmware — it may predate "
                    "the CAL command (reflash ~/PlasticSense-ESP32) or the link "
                    "dropped."
                ),
            )
        return JSONResponse(content={
            "factor": factor,
            "mode": "serial",
            "message": (
                "Calibration procedure: tare with an empty platform, place a "
                "known reference mass W, read R from the live weight, then "
                "POST factor = current_factor * R / W."
            ),
        })

    @app.post("/api/weight/calibration")
    def set_calibration(payload: CalibrationRequest):
        """Applies a new HX711 calibration factor on the firmware (persisted).

        Never invents a factor: the caller must supply a value derived from a
        known reference mass (see GET /api/weight/calibration message).
        """
        send = getattr(esp32_controller, "send_calibration", None)
        if not callable(send):
            raise HTTPException(
                status_code=503,
                detail=(
                    "Mock mode has no scale to calibrate — calibration "
                    "requires the physical ESP32 serial controller."
                ),
            )
        if not esp32_controller.is_connected():
            raise HTTPException(
                status_code=503,
                detail="ESP32 serial not connected; cannot set calibration.",
            )
        import math as _math

        factor = float(payload.factor)
        if not _math.isfinite(factor) or factor == 0.0:
            raise HTTPException(
                status_code=422,
                detail="Calibration factor must be a finite, non-zero number.",
            )
        if not send(factor):
            raise HTTPException(
                status_code=502,
                detail=(
                    "Firmware did not acknowledge CAL_COMPLETE — factor NOT "
                    "applied. Check the serial link / firmware version."
                ),
            )
        logger.info("HX711 calibration factor updated to %s (via API).", factor)
        return JSONResponse(content={
            "status": "calibrated",
            "factor": factor,
            "message": "Calibration factor applied and persisted on the ESP32.",
            "weight": weight_provider.snapshot(),
        })

    @app.post("/api/storage/clear")
    def clear_database():
        """Clears all processing records, resetting dashboard to 0/empty state."""
        deleted = storage.clear_all_records()
        return JSONResponse(content={"status": "clear_success", "deleted_rows": deleted})

    @app.post("/api/storage/seed-demo")
    def seed_demo_data():
        """Loads deterministic baseline demonstration records."""
        count = storage.seed_deterministic_demo_if_empty(force=True)
        return JSONResponse(content={"status": "seed_success", "seeded_rows": count})

    @app.post("/api/storage/reset-demo")
    def reset_demo_data():
        """Alias for seeding deterministic demo records."""
        count = storage.seed_deterministic_demo_if_empty(force=True)
        return JSONResponse(content={"status": "reset_success", "seeded_rows": count})

    return app


# Default application instance
app = create_app()
