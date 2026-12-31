#!/usr/bin/env python3
"""
PlasticSense Application Entrypoint.

Launches the FastAPI web server hosting the PlasticSense Admin Dashboard,
live camera stream, and single-item plastic recycling decision pipeline.

Usage:
    python3 run_plasticsense.py
    python3 run_plasticsense.py --port 8000 --host 0.0.0.0 --camera 0 --conf 0.60
"""

from __future__ import annotations

import argparse
import errno
import logging
import os
import socket
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn
from plasticsense.app import create_app
from plasticsense.portal.routes import detect_lan_ip
from plasticsense.config import (
    DEFAULT_CAMERA_SOURCE,
    DEFAULT_CONF_THRESHOLD,
    FALLBACK_WEIGHTS,
    SERVER_HOST,
    SERVER_PORT,
    WEIGHTS_PATH,
)

logger = logging.getLogger("plasticsense")


def _find_listener(port: int) -> tuple[int, str] | None:
    """Best-effort: (pid, cmdline) of the process LISTENing on `port`.

    Reads /proc directly (no external tools, no extra dependencies). Returns
    None when the holder belongs to another user or cannot be identified.
    """
    inodes: set[str] = set()
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, encoding="ascii", errors="replace") as fh:
                lines = fh.read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            cols = line.split()
            if len(cols) < 10 or cols[3] != "0A":  # 0A = TCP_LISTEN
                continue
            try:
                hex_port = cols[1].rsplit(":", 1)[1]
                if int(hex_port, 16) == port:
                    inodes.add(cols[9])
            except (IndexError, ValueError):
                continue
    if not inodes:
        return None

    for pid_dir in Path("/proc").glob("[0-9]*"):
        fd_dir = pid_dir / "fd"
        try:
            for fd in fd_dir.iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if target.startswith("socket:[") and target[8:-1] in inodes:
                    try:
                        cmdline = (
                            (pid_dir / "cmdline")
                            .read_bytes()
                            .replace(b"\0", b" ")
                            .decode("utf-8", errors="replace")
                            .strip()
                        )
                    except OSError:
                        cmdline = "?"
                    return int(pid_dir.name), cmdline or "?"
        except OSError:
            continue
    return None


def preflight_port(host: str, port: int) -> None:
    """Fail fast, with diagnostics, when the target port is already bound.

    Runs BEFORE the app is created so a duplicate instance never grabs the
    camera or the ESP32 serial port before discovering the conflict.
    """
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, port))
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            return  # Unusual bind problem: let uvicorn report it verbatim.
        holder = _find_listener(port)
        print("=" * 70, file=sys.stderr)
        print(f"  ERROR: Cannot start PlasticSense — port {port} is already in use.", file=sys.stderr)
        if holder:
            pid, cmdline = holder
            print(f"  Listening process: PID {pid} — {cmdline}", file=sys.stderr)
            print(f"  Stop the existing instance first:  kill {pid}", file=sys.stderr)
        else:
            print(
                "  A process outside this user's visibility is bound to the port.",
                file=sys.stderr,
            )
            print(
                f"  Find it with:  ss -tlnp | grep ':{port}'",
                file=sys.stderr,
            )
        print(
            "  (A duplicate instance would also contend for the camera and the "
            "ESP32 serial port.)",
            file=sys.stderr,
        )
        print("=" * 70, file=sys.stderr)
        raise SystemExit(1)
    finally:
        probe.close()


def resolve_weights(custom_weights: str | None = None) -> Path:
    """Finds best available trained model weights."""
    if custom_weights:
        p = Path(custom_weights)
        if p.exists():
            return p
        logger.warning("Specified weights '%s' not found, falling back...", custom_weights)

    for p in FALLBACK_WEIGHTS:
        if p.exists():
            return p

    raise FileNotFoundError(
        f"Could not locate YOLO weights in any of: {[str(p) for p in FALLBACK_WEIGHTS]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PlasticSense AI Recycling Admin Dashboard & Intake System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--host",
        type=str,
        default=SERVER_HOST,
        help="Host interface to bind the web server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=SERVER_PORT,
        help="Port to run the web server on.",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default=str(DEFAULT_CAMERA_SOURCE),
        help="Camera device index (e.g. 0, 1) or path to video file.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help="Initial YOLO11s confidence threshold (0.05 - 0.95).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help=(
            "Path to YOLO weights (.pt). Defaults to PLASTICSENSE_WEIGHTS_PATH "
            "or the PlasticSense YOLO11s V2 testing model."
        ),
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn auto-reload for development.",
    )

    args = parser.parse_args()

    # Fail fast on a duplicate instance BEFORE loading YOLO / opening the
    # camera / serial port (see preflight_port).
    preflight_port(args.host, args.port)

    weights_path = resolve_weights(args.weights)
    cam_source = int(args.camera) if args.camera.isdigit() else args.camera

    print("=" * 70)
    print("  ♻️  PlasticSense — AI Plastic Polymer Recycling Admin System")
    print("=" * 70)
    print(f"  • YOLO11s Model:   {weights_path}")
    print(f"  • Camera Source:   {cam_source}")
    print(f"  • Conf Threshold:  {args.conf:.2f}")
    print(f"  • Server URL:      http://{args.host}:{args.port}")
    print(f"  • Phone portal:    http://{detect_lan_ip()}:{args.port}/portal")
    print("=" * 70)

    application = create_app(
        weights_path=weights_path,
        camera_source=cam_source,
        conf_threshold=args.conf,
    )

    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        log_level="info",
        # An open /video_feed MJPEG response would otherwise keep Uvicorn
        # waiting forever on shutdown, so the lifespan finalizer (which
        # releases the camera and serial port) would never run.
        timeout_graceful_shutdown=3,
    )


if __name__ == "__main__":
    main()
