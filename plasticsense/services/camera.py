"""
Camera Video Streaming & YOLO11s Inference Bridge for PlasticSense.

Integrates OpenCV video capture, fallback demo generators, and real-time
MJPEG stream broadcasting using the existing PolymerDetector.
"""

from __future__ import annotations

import io
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from ml.decision import DecisionEngine, RecyclingDecision, RecyclingStatus
from ml.detector import PolymerDetector
from plasticsense.config import (
    DEBUG_LIVE,
    DEFAULT_CAMERA_SOURCE,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    DEMO_IMAGES_DIR,
    LIVE_CAMERA_ROI,
    LIVE_CONFIRM_FRAMES,
    LIVE_MIN_BOX_AREA,
    WEIGHTS_PATH,
)

logger = logging.getLogger("plasticsense.camera")

# Explicit live-stream states surfaced to the UI/API.
STREAM_CAMERA_UNAVAILABLE = "CAMERA_UNAVAILABLE"
STREAM_NO_DETECTION = "NO_DETECTION"
STREAM_CONFIRMING = "CONFIRMING"
STREAM_DETECTING = "DETECTING"

# Retention window for valid intake snapshots keyed by frame_id. An intake
# request carrying the frame_id the user last saw in the UI is served the exact
# matching frame + decision while it is still fresh. This bridges the gap
# between the live-detection poll and the intake POST without ever reusing a
# detection the user was not shown (unknown/expired frame_ids fall back to the
# current live state, which is validated normally).
INTAKE_SNAPSHOT_TTL_S = 5.0
INTAKE_SNAPSHOT_MAX_ENTRIES = 64


class CameraStreamService:
    """
    Thread-safe camera stream manager that runs real-time YOLO11s detection,
    renders HUD overlays, and yields multipart JPEG chunks for web streaming.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        source: Union[int, str] = DEFAULT_CAMERA_SOURCE,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        auto_start: bool = True,
        roi: Optional[Tuple[float, float, float, float]] = LIVE_CAMERA_ROI,
        min_box_area: float = LIVE_MIN_BOX_AREA,
        confirm_frames: int = LIVE_CONFIRM_FRAMES,
        debug: bool = DEBUG_LIVE,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else WEIGHTS_PATH
        self.source = source
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        # Live-only reliability knobs. ROI/min-size are never applied to the
        # explicit sample-image mode.
        self.roi = roi
        self.min_box_area = min_box_area
        self.confirm_frames = max(1, int(confirm_frames))
        self.debug = debug
        self.camera_available = False
        self.camera_error: Optional[str] = None
        self.stream_state = STREAM_CAMERA_UNAVAILABLE
        self._confirm_materials: List[str] = []
        self._last_reconnect_attempt = 0.0

        # Initialize the existing PolymerDetector
        logger.info("Initializing PolymerDetector with weights: %s", self.weights_path)
        self.detector = PolymerDetector(
            weights_path=str(self.weights_path),
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
        )

        self.cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self.latest_raw_frame: Optional[np.ndarray] = None
        self.latest_annotated_frame: Optional[np.ndarray] = None
        self.latest_decision: Optional[RecyclingDecision] = None
        # The intake snapshot holds the exact valid frame + decision shown to the
        # user so that a confirmation processes precisely what was displayed.
        # It is only valid while it still corresponds to the current frame
        # generation; any subsequent invalid frame clears it (no stale detection).
        self.latest_intake_raw_frame: Optional[np.ndarray] = None
        self.latest_intake_annotated_frame: Optional[np.ndarray] = None
        self.latest_intake_decision: Optional[RecyclingDecision] = None
        # Frame generation the stored intake snapshot belongs to.
        self.latest_intake_frame_id: int = -1
        # Bounded history of recent VALID snapshots keyed by frame_id so an
        # intake request can consume exactly the frame + decision the user was
        # shown (see INTAKE_SNAPSHOT_TTL_S). Entries hold JPEG bytes of the
        # annotated frame to keep memory bounded.
        self._intake_history: "OrderedDict[int, tuple[float, bytes, RecyclingDecision]]" = OrderedDict()
        self.frame_count = 0
        self.fps = 0.0

        # Sample test images for offline/no-webcam demo mode
        self.demo_images = self._load_demo_images()
        self.demo_image_idx = 0
        self.active_sample_image: Optional[np.ndarray] = None
        self.is_sample_mode = False

        if auto_start:
            self.start()

    def _load_demo_images(self) -> List[Path]:
        """Finds candidate test images for demo/test mode."""
        if DEMO_IMAGES_DIR.exists():
            imgs = sorted(list(DEMO_IMAGES_DIR.glob("*.jpg")))
            return imgs
        return []

    
    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        """Opens a camera using a platform-appropriate backend."""
        cap = None

        try:
            src = int(self.source) if str(self.source).isdigit() else self.source
            if os.name == "nt":
                backend = cv2.CAP_DSHOW if isinstance(src, int) else cv2.CAP_ANY
            else:
                backend = cv2.CAP_V4L2 if isinstance(src, int) or str(src).startswith("/dev/") else cv2.CAP_ANY

            cap = cv2.VideoCapture(src, backend)

            if not cap.isOpened() and os.name == "nt":
                cap.release()
                cap = cv2.VideoCapture(src, cv2.CAP_ANY)

            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

                logger.info(
                    "Actual camera resolution: %sx%s (source=%s)",
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    self.source,
                )
                return cap

            logger.error(
                "Could not open camera device %s — device missing, unsupported "
                "pixel format, or exclusively held by another process (a second "
                "app instance or camera tool?). Check camera permissions "
                "and the selected camera source.",
                self.source,
            )

        except Exception:
            logger.exception(
                "Could not open camera device %s", self.source
            )

        if cap is not None:
            cap.release()

        return None

    def _attempt_reconnect(self) -> bool:
        """Releases a dead capture handle and retries opening the camera.

        Called (throttled) from the capture loop when live reads fail, so a
        webcam that was unplugged and plugged back in recovers without an
        application restart. Never falls back to another camera device.
        """
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                logger.debug("Camera release during reconnect failed.", exc_info=True)
            self.cap = None
        cap = self._open_camera()
        if cap is not None and cap.isOpened():
            self.cap = cap
            logger.info("Camera reconnected on %s.", self.source)
            return True
        return False


    def start(self) -> None:
        """Starts background frame polling thread."""
        if self._running:
            return
        self.cap = self._open_camera()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _generate_synthetic_frame(self) -> np.ndarray:
        """
        Creates an informative test/demo frame when neither camera nor sample image is active.
        """
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas[:] = (24, 28, 37)  # Dark slate background

        cv2.putText(
            canvas,
            "PlasticSense - Camera Offline",
            (40, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Connect a USB Webcam or select a Sample Item to test.",
            (40, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (140, 180, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "YOLO11s Inference Engine is Ready",
            (40, 290),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (50, 220, 100),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _generate_camera_unavailable_frame(self) -> np.ndarray:
        """Explicit CAMERA_UNAVAILABLE placeholder (never a dataset/demo image)."""
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas[:] = (18, 18, 30)
        cv2.putText(canvas, "CAMERA UNAVAILABLE", (120, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 240), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Live capture failed. Check the USB webcam.",
                    (70, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, "No sample/demo image is shown in live mode.",
                    (70, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 180, 240), 1, cv2.LINE_AA)
        return canvas

    def _camera_unavailable_decision(self) -> RecyclingDecision:
        return RecyclingDecision(
            status=RecyclingStatus.CAMERA_UNAVAILABLE.value,
            is_valid=False,
            primary_material=None,
            primary_confidence=0.0,
            primary_detection=None,
            detections=[],
            confidence_threshold=self.conf_threshold,
            fps=self.fps,
            inference_time_ms=0.0,
            frame_id=self.frame_count,
        )

    def _capture_loop(self) -> None:
        """Continuous background inference loop."""
        prev_t = time.perf_counter()
        while self._running:
            raw_frame: Optional[np.ndarray] = None
            camera_failed = False

            if self.is_sample_mode and self.active_sample_image is not None:
                # Explicit user-selected sample image (demo/offline testing).
                raw_frame = self.active_sample_image.copy()
            elif self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    raw_frame = frame
                    self.camera_available = True
                    self.camera_error = None
                else:
                    camera_failed = True
            elif not self.is_sample_mode:
                # Live mode with no device at all.
                camera_failed = True

            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            inst_fps = 1.0 / dt if dt > 0 else 30.0
            self.fps = 0.8 * self.fps + 0.2 * inst_fps if self.fps > 0 else inst_fps
            self.frame_count += 1

            # Live capture failure: explicit CAMERA_UNAVAILABLE state. Never fall
            # back to demo/dataset images in live mode.
            if camera_failed and not self.is_sample_mode:
                # Throttled reconnection: recover automatically when the camera
                # is replugged or the contention (second process) clears.
                # (hasattr guard: tests construct this service without __init__
                # and must never trigger a real device reopen.)
                last_attempt = getattr(self, "_last_reconnect_attempt", None)
                if last_attempt is not None and now - last_attempt >= 2.0:
                    self._last_reconnect_attempt = now
                    if self._attempt_reconnect():
                        time.sleep(0.05)
                        continue
                self.camera_available = False
                cam_src = getattr(self, "source", "camera device")
                self.camera_error = (
                    f"Live camera read failed on {cam_src} — check the USB "
                    "cable/node (reconnect attempted every 2s)"
                )
                self.stream_state = STREAM_CAMERA_UNAVAILABLE
                unavailable = self._generate_camera_unavailable_frame()
                decision = self._camera_unavailable_decision()
                if self.debug:
                    logger.debug("Live camera unavailable at frame %d", self.frame_count)
                with self._lock:
                    self.latest_raw_frame = unavailable
                    self.latest_annotated_frame = unavailable
                    self.latest_decision = decision
                    self.latest_intake_raw_frame = None
                    self.latest_intake_annotated_frame = None
                    self.latest_intake_decision = None
                    self.latest_intake_frame_id = -1
                    # Camera failure invalidates all retained intake snapshots.
                    self._intake_history.clear()
                time.sleep(0.05)
                continue

            if raw_frame is None:
                # Only reachable in sample mode when the sample image is missing.
                raw_frame = self._generate_synthetic_frame()

            # Run YOLO11s inference (live mode applies ROI/min-size; sample mode does not).
            is_live = not self.is_sample_mode
            decision = self.detector.predict_frame(
                frame=raw_frame,
                fps=self.fps,
                frame_id=self.frame_count,
                roi=self.roi if is_live else None,
                min_box_area=self.min_box_area if is_live else 0.0,
            )
            decision = self._apply_temporal_confirmation(decision)
            annotated = self.detector.annotate_frame(
                frame=raw_frame,
                decision=decision,
                show_hud=True,
                show_controls=False,
            )

            # Encode the displayed annotated frame once (outside the lock) so
            # recent valid frames can be retained cheaply for intake requests.
            annotated_jpeg: Optional[bytes] = None
            if decision.is_valid:
                try:
                    ok, buf = cv2.imencode(
                        ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90]
                    )
                    if ok:
                        annotated_jpeg = buf.tobytes()
                except Exception as e:
                    logger.debug("Intake snapshot encode note: %s", e)

            now_mono = time.monotonic()
            with self._lock:
                if decision.is_valid:
                    self.stream_state = STREAM_DETECTING
                elif decision.status == RecyclingStatus.CONFIRMING.value:
                    self.stream_state = STREAM_CONFIRMING
                else:
                    self.stream_state = STREAM_NO_DETECTION
                self.latest_raw_frame = raw_frame
                self.latest_annotated_frame = annotated
                self.latest_decision = decision
                if decision.is_valid:
                    self.latest_intake_raw_frame = raw_frame.copy()
                    self.latest_intake_annotated_frame = annotated.copy()
                    self.latest_intake_decision = decision
                    self.latest_intake_frame_id = self.frame_count
                    if annotated_jpeg is not None:
                        self._intake_history[decision.frame_id] = (
                            now_mono, annotated_jpeg, decision,
                        )
                        self._trim_intake_history(now_mono)
                else:
                    # Current frame has no confirmed plastic: invalidate the
                    # *current* intake snapshot so the live view never shows a
                    # stale detection. The bounded frame_id history is kept so
                    # an intake action can still consume the exact (recent,
                    # TTL-fresh) frame the user confirmed in the UI.
                    self.latest_intake_raw_frame = None
                    self.latest_intake_annotated_frame = None
                    self.latest_intake_decision = None
                    self.latest_intake_frame_id = -1

            # Throttle stream slightly to prevent CPU saturation (target ~25-30 fps)
            time.sleep(0.02)

    def _apply_temporal_confirmation(self, decision: RecyclingDecision) -> RecyclingDecision:
        """Require N consecutive live frames of the same polymer before VALID.

        Prevents single-frame flicker/false positives from being surfaced as a
        confirmed material. When ``confirm_frames <= 1`` this is a no-op.
        """
        if self.confirm_frames <= 1:
            return decision
        if decision.is_valid and decision.primary_material:
            material = decision.primary_material
            if not self._confirm_materials or self._confirm_materials[-1] == material:
                self._confirm_materials.append(material)
            else:
                self._confirm_materials = [material]
            self._confirm_materials = self._confirm_materials[-self.confirm_frames:]
            if len(self._confirm_materials) < self.confirm_frames:
                # Not yet confirmed — downgrade so nothing downstream treats it as valid.
                return RecyclingDecision(
                    status=RecyclingStatus.CONFIRMING.value,
                    is_valid=False,
                    primary_material=None,
                    primary_confidence=0.0,
                    primary_detection=None,
                    detections=decision.detections,
                    confidence_threshold=decision.confidence_threshold,
                    fps=decision.fps,
                    inference_time_ms=decision.inference_time_ms,
                    frame_id=decision.frame_id,
                )
            return decision
        # No detection this frame: reset the confirmation window.
        self._confirm_materials = []
        return decision

    @property
    def is_running(self) -> bool:
        """True while the capture loop is active."""
        return self._running

    def get_stream_state(self) -> str:
        """Returns the explicit live-stream state for the UI/API."""
        with self._lock:
            return self.stream_state

    def set_sample_image(self, image_path: Union[str, Path]) -> bool:
        """Sets an active sample image for offline testing."""
        path = Path(image_path)
        if not path.exists():
            return False
        img = cv2.imread(str(path))
        if img is None:
            return False

        with self._lock:
            self.active_sample_image = img
            self.is_sample_mode = True
        return True

    def set_sample_mode(self, enabled: bool) -> None:
        """Toggles between sample image and live webcam feed."""
        with self._lock:
            self.is_sample_mode = enabled

    def set_confidence(self, conf: float) -> None:
        """Updates confidence threshold across detector."""
        self.conf_threshold = conf
        self.detector.set_confidence_threshold(conf)

    def _trim_intake_history(self, now_mono: float) -> None:
        """Drops expired or over-count intake snapshots. Caller holds the lock."""
        history = getattr(self, "_intake_history", None)
        if not history:
            return
        while history:
            frame_id, (ts, _, _) = next(iter(history.items()))
            if now_mono - ts <= INTAKE_SNAPSHOT_TTL_S and len(history) <= INTAKE_SNAPSHOT_MAX_ENTRIES:
                break
            del history[frame_id]

    def get_current_frame_and_decision(
        self,
        requested_frame_id: Optional[int] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[RecyclingDecision]]:
        """Returns the current frame + decision, honouring intake snapshots.

        When ``requested_frame_id`` is provided (the frame the user confirmed in
        the UI) and a matching fresh valid snapshot exists, that exact frame and
        its decision are returned. Otherwise the real current live frame and
        decision are returned — no stale detection is ever reused.
        """
        with self._lock:
            if requested_frame_id is not None:
                history = getattr(self, "_intake_history", None)
                entry = history.get(requested_frame_id) if history else None
                if entry is not None:
                    ts, jpeg_bytes, stored_decision = entry
                    if time.monotonic() - ts <= INTAKE_SNAPSHOT_TTL_S:
                        frame = cv2.imdecode(
                            np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR
                        )
                        if frame is not None:
                            logger.info(
                                "Intake matched retained snapshot frame_id=%s "
                                "material=%s conf=%.3f",
                                requested_frame_id,
                                stored_decision.primary_material,
                                stored_decision.primary_confidence,
                            )
                            return frame, frame, stored_decision
                    del history[requested_frame_id]
                logger.info(
                    "Intake frame_id=%s has no fresh retained snapshot; "
                    "falling back to current live state",
                    requested_frame_id,
                )

            snapshot_current = (
                self.latest_intake_decision is not None
                and self.latest_intake_frame_id == self.frame_count
            )
            if snapshot_current:
                raw = self.latest_intake_raw_frame.copy() if self.latest_intake_raw_frame is not None else None
                ann = self.latest_intake_annotated_frame.copy() if self.latest_intake_annotated_frame is not None else None
                dec = self.latest_intake_decision
                return raw, ann, dec

            raw = self.latest_raw_frame.copy() if self.latest_raw_frame is not None else None
            ann = self.latest_annotated_frame.copy() if self.latest_annotated_frame is not None else None
            dec = self.latest_decision
            return raw, ann, dec

    def detect_single_image(self, image_input: Union[np.ndarray, bytes, Path]) -> Tuple[np.ndarray, RecyclingDecision]:
        """
        Runs one-shot inference on an arbitrary input image.
        """
        if isinstance(image_input, (str, Path)):
            frame = cv2.imread(str(image_input))
            if frame is None:
                raise ValueError(f"Could not load image from {image_input}")
        elif isinstance(image_input, bytes):
            nparr = np.frombuffer(image_input, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Could not decode image bytes")
        else:
            frame = image_input

        decision = self.detector.predict_frame(frame=frame, fps=30.0, frame_id=1)
        annotated = self.detector.annotate_frame(frame=frame, decision=decision, show_hud=True, show_controls=False)
        return annotated, decision

    def generate_mjpeg_stream(self) -> Generator[bytes, None, None]:
        """Yields continuous multipart MJPEG frame stream."""
        while self._running:
            with self._lock:
                frame = self.latest_annotated_frame

            if frame is None:
                frame = self._generate_synthetic_frame()

            # Encode as JPEG
            ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ret:
                time.sleep(0.03)
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
            time.sleep(0.03)

    def close(self) -> None:
        """Cleans up resources and threads."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        logger.info("CameraStreamService closed cleanly.")
