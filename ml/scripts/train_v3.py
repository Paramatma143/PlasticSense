#!/usr/bin/env python3
"""Reproducible, resumable YOLO11s training for PlasticSense V3.

Safe by construction:

* Never copies weights into ``ml/models`` (the V2 and production checkpoints are
  never overwritten). All outputs go under ``--output-dir``.
* Records training arguments, dataset checksum and library versions alongside the
  run so experiments are auditable.
* Supports ``--resume`` for interrupted runs and ``--smoke`` for a fast
  CUDA/memory validation before a long run.

Example smoke test:

    .venv/bin/python ml/scripts/train_v3.py --name smoke_v3 --smoke --device 0

Example controlled run (from the V2 checkpoint):

    .venv/bin/python ml/scripts/train_v3.py --name yolo11s_polymer_v3 \
        --weights ml/models/plasticsense_yolo11s_v2_best.pt \
        --data ml/dataset_v3/data.yaml --epochs 120 --batch 8 --device 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from ultralytics import YOLO


def dataset_fingerprint(data_yaml: Path) -> dict:
    """Cheap, stable fingerprint of the dataset definition (not every image)."""
    digest = hashlib.sha256(data_yaml.read_bytes()).hexdigest()
    counts = {}
    try:
        import yaml

        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        root = Path(cfg["path"]) if Path(cfg["path"]).is_absolute() else (data_yaml.parent / cfg["path"]).resolve()
        for split in ("train", "val", "test"):
            rel = cfg.get(split)
            if rel:
                counts[split] = sum(1 for _ in (root / rel).glob("*"))
    except Exception as exc:  # pragma: no cover - best effort audit
        counts["error"] = str(exc)
    return {"data_yaml": str(data_yaml), "sha256": digest, "split_counts": counts}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def train(args: argparse.Namespace) -> Path:
    import torch
    import ultralytics

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    # Resolve to an absolute path so Ultralytics does not prefix its runs/detect dir.
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = 3 if args.smoke else args.epochs
    fraction = 0.03 if args.smoke else args.fraction
    batch = min(args.batch, 4) if args.smoke else args.batch
    name = args.name

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    metadata = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit(),
        "python": sys.version,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dataset": dataset_fingerprint(data_yaml),
        "args": vars(args),
    }

    model = YOLO(str(args.weights))
    if args.resume and args.weights.endswith("last.pt"):
        model = YOLO(str(args.weights))

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        amp=args.amp,
        fraction=fraction,
        project=str(output_dir),
        name=name,
        exist_ok=args.resume,
        resume=args.resume,
        save_period=args.save_period,
        plots=True,
        verbose=True,
    )

    save_dir = Path(getattr(results, "save_dir", output_dir / name))
    metadata["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    metadata["save_dir"] = str(save_dir)
    (save_dir / "plasticsense_train_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Best weights: {save_dir / 'weights' / 'best.pt'}")
    return save_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="PlasticSense V3 YOLO11s training")
    parser.add_argument("--data", default="ml/dataset_v2/data.yaml")
    parser.add_argument("--weights", default="ml/models/plasticsense_yolo11s_v2_best.pt",
                        help="Initial checkpoint (default: V2). Use a run's last.pt with --resume to continue.")
    parser.add_argument("--output-dir", default="ml/runs/yolo11s_polymer_v3")
    parser.add_argument("--name", default="run")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-period", type=int, default=10, help="Save a checkpoint every N epochs (-1 = off)")
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--amp", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fast 3-epoch, small-fraction validation run")
    args = parser.parse_args()

    try:
        train(args)
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
