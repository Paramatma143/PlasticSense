#!/usr/bin/env python3
"""Benchmark YOLO11s CPU inference latency/FPS for the PlasticSense report."""
import argparse
import statistics
import time

import numpy as np
import torch
from ultralytics import YOLO


def bench(weights, imgsz, hw, n, warmup, device="cpu", threads=None):
    if threads:
        torch.set_num_threads(threads)
    model = YOLO(weights)
    frame = np.random.randint(0, 255, (hw[1], hw[0], 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(source=frame, imgsz=imgsz, device=device, verbose=False)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(source=frame, imgsz=imgsz, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "imgsz": imgsz,
        "frame_hw": list(hw),
        "device": device,
        "threads": torch.get_num_threads(),
        "n": n,
        "mean_ms": round(statistics.mean(times), 2),
        "median_ms": round(statistics.median(times), 2),
        "p95_ms": round(times[int(0.95 * (len(times) - 1))], 2),
        "fps_mean": round(1000.0 / statistics.mean(times), 2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="ml/models/plasticsense_yolo11s_v2_best.pt")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    results = []
    for imgsz, hw in ((640, (640, 480)), (640, (640, 640)), (416, (640, 480)), (320, (640, 480))):
        results.append(bench(args.weights, imgsz, hw, args.n, args.warmup,
                             threads=args.threads or None))
    for r in results:
        print(r)
