#!/usr/bin/env python3
"""
Live-camera detection diagnostic for PlasticSense.

Answers the question "why was this object not detected?" with evidence
instead of guesswork. For a single captured frame it reports:

1. Frame geometry  — resolution, dtype, channel count, aspect ratio.
2. Colour signal   — per-channel means and a saturation histogram, so a
   monochrome / desaturated feed (which makes colour-based polymer classes
   impossible) is obvious.
3. Raw YOLO output — EVERY prediction (class id, class name, confidence,
   pixel box and normalized box) down to ``--min-conf``, including the ones
   below the operating threshold.
4. Filter verdicts — for every raw box: confidence gate, ROI centre gate,
   ROI overlap gate and size gate, exactly as the live pipeline applies them.
5. Rotation sweep — the same frame rotated by 0/90/180/270 degrees, so a
   physically rotated camera mount can be detected from the confidence drop.

The camera is normally held exclusively by the running PlasticSense server.
Use ``--mjpeg-url http://127.0.0.1:8000/video_feed`` to diagnose a live
frame without grabbing the device.

Usage:
    python3 ml/scripts/live_diagnose.py --source /dev/video2
    python3 ml/scripts/live_diagnose.py --mjpeg-url http://127.0.0.1:8000/video_feed
    python3 ml/scripts/live_diagnose.py --image some_frame.jpg
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from ultralytics import YOLO

from ml.detector import filter_rejection_reason

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("live_diagnose")

DEFAULT_WEIGHTS = PROJECT_ROOT / "ml" / "models" / "plasticsense_yolo11s_v2_best.pt"
# Mirrors plasticsense.config LIVE_CAMERA_ROI / LIVE_MIN_BOX_AREA /
# LIVE_MAX_BOX_AREA / LIVE_MIN_ROI_OVERLAP / DEFAULT_CONF_THRESHOLD.
DEFAULT_ROI = (0.30, 0.15, 0.88, 0.68)
DEFAULT_MIN_BOX_AREA = 0.002
DEFAULT_MAX_BOX_AREA = 0.50
DEFAULT_MIN_ROI_OVERLAP = 0.60
DEFAULT_CONF = 0.35


# ---------------------------------------------------------------------------
# Frame acquisition
# ---------------------------------------------------------------------------
def grab_from_device(source: str) -> Optional[np.ndarray]:
    """Opens a V4L2 device directly and returns one frame."""
    src: Any = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    if not cap.isOpened():
        logger.error(
            "Could not open camera %r — it is probably held by the running "
            "PlasticSense server. Use --mjpeg-url instead.", source
        )
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    logger.info(
        "Device %s negotiated: %sx%s fourcc=%s fps=%.1f",
        source,
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("latin-1"),
        cap.get(cv2.CAP_PROP_FPS),
    )

    frame = None
    for _ in range(30):
        ok, candidate = cap.read()
        if ok and candidate is not None:
            frame = candidate
    cap.release()
    return frame


def grab_from_mjpeg(url: str) -> Optional[np.ndarray]:
    """Pulls one frame out of the running server's MJPEG stream."""
    try:
        response = urllib.request.urlopen(url, timeout=15)
    except Exception as exc:  # noqa: BLE001 - diagnostic tool
        logger.error("Could not open MJPEG stream %r: %s", url, exc)
        return None

    buffer = b""
    frame = None
    try:
        while frame is None:
            chunk = response.read(4096)
            if not chunk:
                break
            buffer += chunk
            start = buffer.find(b"\xff\xd8")
            end = buffer.find(b"\xff\xd9")
            if start == -1 or end == -1 or end < start:
                continue
            data = buffer[start:end + 2]
            buffer = buffer[end + 2:]
            decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if decoded is not None:
                frame = decoded
    finally:
        response.close()
    return frame


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def report_frame_geometry(frame: np.ndarray, label: str) -> None:
    h, w = frame.shape[:2]
    print(f"\n=== FRAME GEOMETRY ({label}) ===")
    print(f"  resolution      : {w}x{h}  (aspect {w / h:.3f})")
    print(f"  dtype / channels: {frame.dtype} / {frame.shape[2] if frame.ndim == 3 else 1}")
    print(f"  colour order    : BGR (OpenCV native)")


def report_colour(frame: np.ndarray, label: str) -> None:
    if frame.ndim != 3 or frame.shape[2] != 3:
        print(f"\n=== COLOUR ({label}) ===\n  frame is NOT 3-channel BGR")
        return

    pixels = frame.reshape(-1, 3).astype(np.float32)
    mean_bgr = pixels.mean(axis=0)
    saturation = pixels.max(axis=1) - pixels.min(axis=1)
    colour_fraction = float((saturation > 25).mean())

    print(f"\n=== COLOUR ({label}) ===")
    print(f"  mean B,G,R      : ({mean_bgr[0]:.1f}, {mean_bgr[1]:.1f}, {mean_bgr[2]:.1f})")
    print(f"  mean R-G        : {mean_bgr[2] - mean_bgr[1]:+.2f}")
    print(f"  mean R-B        : {mean_bgr[2] - mean_bgr[0]:+.2f}")
    print(f"  saturation mean : {saturation.mean():.2f} / 255")
    print(f"  saturation p99  : {np.percentile(saturation, 99):.0f} / 255")
    print(f"  pixels sat>25   : {colour_fraction * 100:.2f} %")
    if saturation.mean() < 20:
        print(
            "  !! WARNING: the frame is effectively MONOCHROME. A colour-trained "
            "detector\n     cannot separate purple/amber/blue polymer classes "
            "on such a feed."
        )

    # Locate the most colourful region: a purple container would show up here.
    mask = (saturation > 25).astype(np.uint8) * 255
    if mask.any():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        h, w = frame.shape[:2]
        for contour in contours:
            if cv2.contourArea(contour) < 200:
                continue
            x, y, cw, ch = cv2.boundingRect(contour)
            patch = frame[y:y + ch, x:x + cw]
            pm = patch.reshape(-1, 3).astype(np.float32).mean(axis=0)
            print(
                f"  colour blob     : px[{x}-{x + cw}] py[{y}-{y + ch}] "
                f"norm[{x / w:.3f}-{((x + cw) / w):.3f}]"
                f"[{y / h:.3f}-{((y + ch) / h):.3f}] "
                f"meanBGR=({pm[0]:.0f},{pm[1]:.0f},{pm[2]:.0f})"
            )


def report_raw_predictions(
    model: YOLO,
    frame: np.ndarray,
    label: str,
    min_conf: float,
    conf_threshold: float,
    roi: Optional[Tuple[float, float, float, float]],
    min_box_area: float,
    max_box_area: float,
    min_roi_overlap: float,
) -> List[Dict[str, Any]]:
    results = model.predict(
        source=frame, conf=min_conf, iou=0.45, imgsz=640, verbose=False
    )[0]
    boxes = results.boxes

    print(f"\n=== RAW YOLO PREDICTIONS ({label}) @ conf>={min_conf} ===")
    if boxes is None or len(boxes) == 0:
        print("  (no predictions at all — the model sees nothing here)")
        return []

    rows: List[Dict[str, Any]] = []
    for index in range(len(boxes)):
        cls_id = int(boxes.cls[index].item())
        cls_name = results.names.get(cls_id, f"Class_{cls_id}")
        conf = float(boxes.conf[index].item())
        xyxy = [float(v) for v in boxes.xyxy[index].tolist()]
        xywhn = [float(v) for v in boxes.xywhn[index].tolist()]

        conf_verdict = "PASS" if conf >= conf_threshold else "FAIL(conf)"
        size_reason = filter_rejection_reason(
            xywhn[0], xywhn[1], xywhn[2], xywhn[3],
            roi=None, min_box_area=min_box_area, max_box_area=max_box_area,
        )
        roi_reason = filter_rejection_reason(
            xywhn[0], xywhn[1], xywhn[2], xywhn[3],
            roi=roi, min_box_area=0.0, max_box_area=1.0, min_roi_overlap=min_roi_overlap,
        )
        area = xywhn[2] * xywhn[3]
        print(
            f"  id={cls_id} name={cls_name:<5} conf={conf:.4f} "
            f"xyxy=[{xyxy[0]:.1f},{xyxy[1]:.1f},{xyxy[2]:.1f},{xyxy[3]:.1f}] "
            f"xywhn=[{xywhn[0]:.3f},{xywhn[1]:.3f},{xywhn[2]:.3f},{xywhn[3]:.3f}] "
            f"area={area:.4f}"
        )
        print(
            f"      conf_gate={conf_verdict}  size_gate="
            f"{'PASS' if size_reason is None else 'FAIL(' + size_reason + ')'}"
        )
        print(
            f"      roi_gate={'PASS' if roi_reason is None else 'FAIL(' + roi_reason + ')'}"
        )
        rows.append(
            {
                "cls_id": cls_id,
                "cls_name": cls_name,
                "conf": conf,
                "xyxy": xyxy,
                "xywhn": xywhn,
                "conf_pass": conf >= conf_threshold,
                "size_pass": size_reason is None,
                "roi_pass": roi_reason is None,
            }
        )

    survivors = [
        r for r in rows if r["conf_pass"] and r["size_pass"] and r["roi_pass"]
    ]
    print(
        f"  -> {len(rows)} raw boxes, {len(survivors)} survive "
        f"conf+size+ROI filters (operating threshold {conf_threshold:.2f})"
    )
    return rows


def report_rotation_sweep(
    model: YOLO,
    frame: np.ndarray,
    min_conf: float,
    conf_threshold: float,
) -> None:
    print("\n=== ROTATION SWEEP (best confidence per orientation) ===")
    for angle in (0, 90, 180, 270):
        if angle == 0:
            rotated = frame
        elif angle == 90:
            rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180:
            rotated = cv2.rotate(frame, cv2.ROTATE_180)
        else:
            rotated = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        results = model.predict(
            source=rotated, conf=min_conf, iou=0.45, imgsz=640, verbose=False
        )[0]
        boxes = results.boxes
        best = 0.0
        best_name = "-"
        count = 0
        if boxes is not None and len(boxes) > 0:
            for index in range(len(boxes)):
                conf = float(boxes.conf[index].item())
                if conf >= min_conf:
                    count += 1
                if conf > best:
                    best = conf
                    best_name = results.names.get(
                        int(boxes.cls[index].item()), "?"
                    )
        marker = "  <-- best" if best >= conf_threshold else ""
        print(
            f"  {angle:>3} deg: boxes={count:<3} best_conf={best:.4f} "
            f"({best_name}){marker}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PlasticSense live-camera detection diagnostic.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", type=str, default=None,
                        help="Camera device path or index.")
    parser.add_argument("--mjpeg-url", type=str, default=None,
                        help="MJPEG URL of a running PlasticSense server.")
    parser.add_argument("--image", type=str, default=None,
                        help="Analyse a saved image instead of a live frame.")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS),
                        help="Model checkpoint.")
    parser.add_argument("--min-conf", type=float, default=0.001,
                        help="Lowest confidence to report (raw predictions).")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF,
                        help="Operating confidence threshold.")
    parser.add_argument("--roi", type=str, default=None,
                        help="Live ROI 'x1,y1,x2,y2'; default: app default.")
    parser.add_argument("--min-box-area", type=float, default=DEFAULT_MIN_BOX_AREA)
    parser.add_argument("--max-box-area", type=float, default=DEFAULT_MAX_BOX_AREA)
    parser.add_argument("--min-roi-overlap", type=float, default=DEFAULT_MIN_ROI_OVERLAP)
    parser.add_argument("--no-rotation-sweep", action="store_true")
    parser.add_argument("--save", type=str, default=None,
                        help="Write the analysed frame to this path.")
    args = parser.parse_args()

    roi = DEFAULT_ROI
    if args.roi:
        roi = tuple(float(v) for v in args.roi.split(","))  # type: ignore[assignment]

    frame: Optional[np.ndarray] = None
    label = "live"
    if args.image:
        frame = cv2.imread(args.image)
        label = args.image
    elif args.mjpeg_url:
        frame = grab_from_mjpeg(args.mjpeg_url)
        label = args.mjpeg_url
    elif args.source:
        frame = grab_from_device(args.source)
        label = args.source
    else:
        parser.error("Provide --source, --mjpeg-url or --image")

    if frame is None:
        logger.error("No frame captured — nothing to analyse.")
        raise SystemExit(2)

    print("=" * 78)
    print(f"  PlasticSense live diagnostic — frame source: {label}")
    print("=" * 78)

    report_frame_geometry(frame, label)
    report_colour(frame, label)

    weights = Path(args.weights)
    if not weights.exists():
        logger.error("Weights not found: %s", weights)
        raise SystemExit(2)
    model = YOLO(str(weights))
    print(f"\n=== MODEL ===\n  weights: {weights}\n  classes: {model.names}")

    report_raw_predictions(
        model, frame, label,
        min_conf=args.min_conf,
        conf_threshold=args.conf,
        roi=roi,
        min_box_area=args.min_box_area,
        max_box_area=args.max_box_area,
        min_roi_overlap=args.min_roi_overlap,
    )

    if not args.no_rotation_sweep:
        report_rotation_sweep(model, frame, args.min_conf, args.conf)

    if args.save:
        out = args.save
        if not os.path.splitext(out)[1]:
            out = f"{out}.jpg"
        cv2.imwrite(out, frame)
        print(f"\n  analysed frame written to {out}")


if __name__ == "__main__":
    main()
