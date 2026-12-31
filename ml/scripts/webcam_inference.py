#!/usr/bin/env python3
"""
Real-Time Laptop Webcam Inference Application for AI Plastic Polymer Classification.

Features:
- Live video stream capture from laptop webcam or video file using OpenCV.
- Real-time YOLO11s inference accelerated by CUDA GPU (with CPU fallback).
- Multi-object detection across 6 polymer classes: PET, HDPE, PVC, LDPE, PP, PS.
- Visual bounding boxes, confidence tags, and primary (highest-confidence) polymer highlight.
- Real-time status display: VALID (recognized polymer >= threshold) vs INVALID / UNKNOWN.
- Rolling average FPS and inference latency telemetry.
- Dynamic runtime confidence threshold adjustment (+/- keys, initial: 0.35).
- Instant snapshot capture ('S' key) saving annotated frame and structured JSON metadata.
- Modular decision callback hooks for future ESP32, load cell, and recycling routing logic.
- Press 'Q' or ESC to quit cleanly.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

# Ensure project root is in sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from ml.decision import DecisionEngine, RecyclingDecision
from ml.detector import PolymerDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("webcam_inference")


class WebcamInferenceApp:
    """
    Main application managing video capture, real-time inference loop,
    HUD rendering, user inputs, and output persistence.
    """

    def __init__(
        self,
        weights_path: Union[str, Path] = "ml/runs/yolo11s_polymer_60ep/weights/best.pt",
        source: Union[int, str] = 0,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
        imgsz: int = 640,
        width: Optional[int] = 1280,
        height: Optional[int] = 720,
        fps_target: Optional[int] = 30,
        headless: bool = False,
        snapshot_dir: Optional[Path] = None,
        record_path: Optional[Path] = None,
        max_frames: Optional[int] = None,
        decision_callback: Optional[Any] = None,
    ) -> None:
        self.source = source
        self.headless = headless
        self.max_frames = max_frames
        self.window_name = "AI Plastic Recycling - Real-Time Polymer Detection"

        # Initialize detector
        self.detector = PolymerDetector(
            weights_path=weights_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            device=device,
            imgsz=imgsz,
        )

        if decision_callback:
            self.detector.decision_engine.register_callback(decision_callback)

        self.cap: Optional[cv2.VideoCapture] = None
        self.width = width
        self.height = height
        self.fps_target = fps_target

        self.snapshot_dir = (
            snapshot_dir
            if snapshot_dir
            else Path("ml/runs/webcam_snapshots")
        )
        self.record_path = record_path
        self.video_writer: Optional[cv2.VideoWriter] = None

        # Telemetry state
        self.frame_count = 0
        self.prev_time = time.perf_counter()
        self.smoothed_fps = 0.0
        self.fps_alpha = 0.15  # Exponential moving average factor

        self.last_decision: Optional[RecyclingDecision] = None
        self.is_running = False

    def open_capture(self) -> cv2.VideoCapture:
        """Initializes and configures the OpenCV video capture source."""
        source_val: Union[int, str] = self.source
        # Convert digit strings to integer camera indices
        if isinstance(source_val, str) and source_val.isdigit():
            source_val = int(source_val)

        logger.info("Opening video source: %s", source_val)
        cap = cv2.VideoCapture(source_val)

        if not cap.isOpened():
            raise RuntimeError(
                f"Failed to open video source: '{self.source}'. "
                "Ensure your webcam is connected, not used by another application, "
                "or specify a valid video file path with --source."
            )

        if isinstance(source_val, int):
            # Attempt to set camera capture resolution and framerate
            if self.width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            if self.height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if self.fps_target:
                cap.set(cv2.CAP_PROP_FPS, self.fps_target)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        logger.info(
            "Video stream active: %dx%d @ %.1f FPS (Source: %s)",
            actual_w,
            actual_h,
            actual_fps,
            self.source,
        )

        return cap

    def _init_video_writer(self, frame_w: int, frame_h: int, fps: float) -> None:
        """Initializes VideoWriter if recording is requested."""
        if not self.record_path:
            return
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        record_fps = fps if fps > 5.0 else 30.0
        self.video_writer = cv2.VideoWriter(
            str(self.record_path),
            fourcc,
            record_fps,
            (frame_w, frame_h),
        )
        logger.info("Recording session output to: %s", self.record_path)

    def save_snapshot(self, raw_frame: np.ndarray, annotated_frame: np.ndarray, decision: RecyclingDecision) -> Path:
        """Saves current frame snapshot and JSON detection metadata."""
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        ms_str = f"{int((time.time() % 1) * 1000):03d}"
        base_name = f"snapshot_{timestamp_str}_{ms_str}"

        img_path = self.snapshot_dir / f"{base_name}.jpg"
        json_path = self.snapshot_dir / f"{base_name}.json"

        cv2.imwrite(str(img_path), annotated_frame)
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(decision.to_json(indent=2))

        logger.info("Saved snapshot image: %s", img_path)
        logger.info("Saved snapshot JSON: %s", json_path)
        return img_path

    def run(self) -> None:
        """Main real-time webcam inference application loop."""
        self.cap = self.open_capture()
        self.is_running = True
        self.frame_count = 0
        self.prev_time = time.perf_counter()

        logger.info("Starting real-time inference loop. Press 'Q' to quit.")

        if not self.headless:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        try:
            while self.is_running:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    logger.warning("End of video stream or failed to grab frame.")
                    break

                self.frame_count += 1
                curr_time = time.perf_counter()
                dt = curr_time - self.prev_time
                self.prev_time = curr_time

                instant_fps = 1.0 / dt if dt > 0 else 0.0
                if self.smoothed_fps == 0.0:
                    self.smoothed_fps = instant_fps
                else:
                    self.smoothed_fps = (
                        self.fps_alpha * instant_fps
                        + (1.0 - self.fps_alpha) * self.smoothed_fps
                    )

                # Execute YOLO inference & decision resolution
                decision = self.detector.predict_frame(
                    frame=frame,
                    fps=self.smoothed_fps,
                    frame_id=self.frame_count,
                    detect_candidates=True,
                )
                self.last_decision = decision

                # Annotate bounding boxes and status HUD
                annotated_frame = self.detector.annotate_frame(
                    frame=frame,
                    decision=decision,
                    show_hud=True,
                    show_controls=True,
                )

                # Record frame if requested
                if self.video_writer is not None:
                    self.video_writer.write(annotated_frame)
                elif self.record_path is not None:
                    h, w = annotated_frame.shape[:2]
                    self._init_video_writer(w, h, self.smoothed_fps)
                    if self.video_writer is not None:
                        self.video_writer.write(annotated_frame)

                # GUI Window Display & Keyboard input handling
                if not self.headless:
                    cv2.imshow(self.window_name, annotated_frame)
                    key = cv2.waitKey(1) & 0xFF

                    # Key handlers
                    if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                        logger.info("Exit requested by user key press.")
                        self.is_running = False
                        break
                    elif key in (ord("+"), ord("="), ord("k")):  # Increase threshold
                        new_conf = min(0.95, self.detector.conf_threshold + 0.05)
                        self.detector.set_confidence_threshold(new_conf)
                        logger.info("Confidence threshold set to: %.2f", new_conf)
                    elif key in (ord("-"), ord("_"), ord("j")):  # Decrease threshold
                        new_conf = max(0.05, self.detector.conf_threshold - 0.05)
                        self.detector.set_confidence_threshold(new_conf)
                        logger.info("Confidence threshold set to: %.2f", new_conf)
                    elif key in (ord("s"), ord("S")):  # Take snapshot
                        snap_file = self.save_snapshot(frame, annotated_frame, decision)
                        logger.info("Snapshot saved: %s", snap_file)

                # Check max frames for automated testing
                if self.max_frames and self.frame_count >= self.max_frames:
                    logger.info("Reached maximum frames limit: %d", self.max_frames)
                    break

        except KeyboardInterrupt:
            logger.info("Process interrupted by user (Ctrl+C).")

        finally:
            self.cleanup()

    def cleanup(self) -> None:
        """Releases video capture and closes OpenCV windows cleanly."""
        logger.info("Cleaning up resources...")
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        if not self.headless:
            cv2.destroyAllWindows()
            # On Linux/Wayland/X11, run waitKey slightly to allow window destroy events to flush
            cv2.waitKey(1)

        logger.info("Webcam inference session ended cleanly.")


def resolve_model_weights(custom_path: Optional[str], project_root: Path) -> Path:
    """Finds the model weights file with fallback cascade."""
    candidates = []
    if custom_path:
        candidates.append(Path(custom_path))
    candidates.extend([
        project_root / "ml" / "runs" / "yolo11s_polymer_60ep" / "weights" / "best.pt",
        project_root / "ml" / "models" / "best.pt",
        project_root / "ml" / "runs" / "yolo11n_polymer_60ep" / "weights" / "best.pt",
        project_root / "yolo11s.pt",
        project_root / "yolo11n.pt",
    ])

    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        f"Could not locate model weights. Checked candidates: {[str(c) for c in candidates]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time laptop webcam inference application for AI plastic polymer recycling.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to YOLO weights (.pt). Default: ml/runs/yolo11s_polymer_60ep/weights/best.pt",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera device index (e.g. 0, 1) or path to a video file.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Initial confidence threshold (0.05 to 0.95; frozen operating point 0.35).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for Non-Maximum Suppression (NMS).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device: 'cuda', 'cuda:0', 'cpu'. Auto-detects CUDA if omitted.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image resolution (square dimension).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Target camera capture width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Target camera capture height.",
    )
    parser.add_argument(
        "--record",
        type=str,
        default=None,
        help="Optional path to record output video (e.g. ml/runs/webcam_output.mp4).",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        default="ml/runs/webcam_snapshots",
        help="Directory where 'S' key snapshots and JSON metadata are saved.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening GUI window (for automated testing or headless servers).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Exit automatically after processing this number of frames.",
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent
    weights_path = resolve_model_weights(args.weights, project_root)
    source_arg: Union[int, str] = int(args.source) if args.source.isdigit() else args.source

    record_p = Path(args.record) if args.record else None
    snapshot_p = Path(args.snapshot_dir) if args.snapshot_dir else None

    logger.info("Initializing AI Recycling Webcam Inference Application...")
    logger.info("Weights: %s", weights_path)
    logger.info("Source: %s", source_arg)
    logger.info("Initial Confidence: %.2f", args.conf)

    app = WebcamInferenceApp(
        weights_path=weights_path,
        source=source_arg,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
        imgsz=args.imgsz,
        width=args.width,
        height=args.height,
        headless=args.headless,
        snapshot_dir=snapshot_p,
        record_path=record_p,
        max_frames=args.max_frames,
    )

    app.run()


if __name__ == "__main__":
    main()
