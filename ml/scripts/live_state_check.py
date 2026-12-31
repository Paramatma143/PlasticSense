#!/usr/bin/env python3
"""Live smoke check of the explicit runtime states on a real camera.

Runs the real ``CameraStreamService`` against a camera source for a short
while and reports which decision / stream states were observed. It is a
diagnostic tool: it never writes to the dataset, the database or the model.

Example:
    python ml/scripts/live_state_check.py --source /dev/video0 --seconds 12
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter

from plasticsense.services.camera import CameraStreamService


def main() -> int:
    parser = argparse.ArgumentParser(description="Live runtime-state smoke check.")
    parser.add_argument("--source", default="/dev/video0")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    service = CameraStreamService(
        weights_path=args.weights,
        source=args.source,
        auto_start=True,
    )
    service.start()
    deadline = time.time() + args.seconds
    status_counts: Counter = Counter()
    state_counts: Counter = Counter()
    materials: Counter = Counter()
    frames = 0
    try:
        while time.time() < deadline:
            decision = service.latest_decision
            if decision is not None:
                frames += 1
                status_counts[decision.status] += 1
                if decision.primary_material:
                    materials[decision.primary_material] += 1
            state_counts[service.get_stream_state()] += 1
            time.sleep(0.1)
    finally:
        service.close()

    print(json.dumps({
        "source": args.source,
        "seconds": args.seconds,
        "frames_observed": frames,
        "decision_status_counts": dict(status_counts),
        "stream_state_counts": dict(state_counts),
        "materials": dict(materials),
        "camera_available": service.camera_available,
        "camera_error": service.camera_error,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
