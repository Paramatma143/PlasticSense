#!/usr/bin/env python3
"""Export raw YOLO predictions for a dataset split to a reusable .npz cache.

Predictions are exported at a very low confidence floor (0.001) so that metric
computation and threshold selection can later be re-run offline without
re-running the model (see eval_detailed.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_predictions")

from ultralytics import YOLO  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_split_images(data_yaml: Path, split: str) -> list[Path]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if "path" in cfg and not Path(cfg["path"]).is_absolute():
        cfg["path"] = str((Path(cfg["path"]).resolve()))
    rel = cfg.get(split)
    if not rel:
        raise ValueError(f"data.yaml has no '{split}' key")
    split_dir = Path(cfg["path"]) / rel
    images = sorted(
        p for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No images found in {split_dir} for split '{split}'")
    return images


def export_predictions(
    weights: Path,
    data_yaml: Path,
    split: str,
    imgsz: int,
    batch: int,
    device: str,
    out_npz: Path,
) -> None:
    model = YOLO(str(weights))
    names = model.names

    images = resolve_split_images(data_yaml, split)
    logger.info("Split %s size: %d images", split, len(images))

    records: list[dict] = []
    # Process in explicit chunks: passing a large path list to predict() in this
    # Ultralytics build preloads every image into one tensor and OOMs a 6 GB GPU.
    for start in range(0, len(images), batch):
        chunk = images[start:start + batch]
        results = model.predict(
            source=chunk,
            imgsz=imgsz,
            device=device,
            conf=0.001,
            iou=0.45,
            max_det=300,
            verbose=False,
        )
        for res in results:
            image_path = Path(res.path)
            img_h, img_w = res.orig_shape[:2]
            boxes, confs, clss = [], [], []
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.tolist()
                confs = res.boxes.conf.tolist()
                clss = [int(c) for c in res.boxes.cls.tolist()]
            records.append({
                "image": str(image_path),
                "width": int(img_w),
                "height": int(img_h),
                "boxes_xyxy": boxes,
                "confidences": confs,
                "class_ids": clss,
            })
        logger.info("Exported %d/%d images", min(start + batch, len(images)), len(images))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        records=np.array(records, dtype=object),
        names=np.array(list(names.items()), dtype=object),
        weights=str(weights),
        data_yaml=str(data_yaml),
        split=split,
        imgsz=imgsz,
    )
    manifest = {
        "weights": str(weights),
        "data": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "images": len(records),
        "num_predictions": sum(len(r["boxes_xyxy"]) for r in records),
        "names": names,
    }
    (out_npz.parent / (out_npz.stem + ".json")).write_text(json.dumps(manifest, indent=2))
    logger.info("Exported %d images / %d raw predictions to %s", len(records), manifest["num_predictions"], out_npz)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default="ml/models/plasticsense_yolo11s_v2_best.pt")
    parser.add_argument("--data", type=Path, default="ml/dataset_v2/data.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output .npz path (default: ml/runs/predictions_<split>.npz)")
    args = parser.parse_args()

    out = args.output or Path(f"ml/runs/predictions_{args.split}.npz")
    try:
        export_predictions(args.weights, args.data, args.split, args.imgsz, args.batch, args.device, out)
    except Exception:
        logger.exception("Prediction export failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())