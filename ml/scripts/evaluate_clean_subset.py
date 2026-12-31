#!/usr/bin/env python3
"""Evaluate competing detectors only on V4 test images the V2 pool never saw.

Evaluating a V2-trained model on the full V4 test split is unfair *in the other
direction*: ~61% of the V4 test images are byte-identical to images in the V2
training pool (see ``ml/scripts/audit_v2_leakage.py``), so that score measures
memorisation. To compare two models honestly, keep only the V4 test images whose
nearest V2-training neighbour is farther than dHash 6, build a symlinked split
and evaluate both models on it.

Writes ``ml/reports/v4/clean_subset_comparison.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_dataset_v3 import NEAR_DUP_HAMMING, dhash  # noqa: E402

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def build_clean_split(v2_train: Path, v4_test: Path, out: Path) -> tuple[Path, int, int]:
    reference = np.array([dhash(p) for p in images(v2_train)], dtype=np.uint64)
    test_images = images(v4_test / "images")
    kept = [
        path for path in test_images
        if int(np.bitwise_count(reference ^ np.uint64(dhash(path))).min()) > NEAR_DUP_HAMMING
    ]

    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir(parents=True)
    for path in kept:
        (out / "images" / path.name).symlink_to(path)
        label = v4_test / "labels" / f"{path.stem}.txt"
        if label.exists():
            (out / "labels" / label.name).symlink_to(label)
        else:
            (out / "labels" / f"{path.stem}.txt").write_text("", encoding="utf-8")

    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images\nval: images\ntest: images\n\n"
        "names:\n  0: PET\n  1: HDPE\n  2: PVC\n  3: LDPE\n  4: PP\n  5: PS\n",
        encoding="utf-8",
    )
    return out / "data.yaml", len(kept), len(test_images)


def metrics(model: YOLO, data: Path, imgsz: int) -> dict:
    result = model.val(data=str(data), split="test", imgsz=imgsz, device="cpu",
                       plots=False, verbose=False)
    box = result.box
    ap50 = list(box.ap50) if len(box.ap50) else []
    ap = list(box.ap) if len(box.ap) else []
    per_class = {}
    for row, class_id in enumerate(box.ap_class_index):
        class_id = int(class_id)
        per_class[result.names[class_id]] = {
            "precision": round(float(box.p[class_id]), 4),
            "recall": round(float(box.r[class_id]), 4),
            "map50": round(float(ap50[row]), 4),
            "map50_95": round(float(ap[row]), 4),
        }
    return {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "per_class": per_class,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate on the leak-free-for-both subset.")
    parser.add_argument("--v2-train", default="ml/dataset_v2/train/images")
    parser.add_argument("--v4-test", default="ml/dataset_v4/test")
    parser.add_argument("--work-dir", default="/tmp/plasticsense_v4_test_clean")
    parser.add_argument("--candidate", default="runs/detect/ml/runs/yolo11s_v4_candidate/weights/best.pt")
    parser.add_argument("--active", default="ml/models/plasticsense_yolo11s_v2_best.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--out", default="ml/reports/v4/clean_subset_comparison.json")
    args = parser.parse_args()

    data, kept, total = build_clean_split(
        Path(args.v2_train).resolve(), Path(args.v4_test).resolve(), Path(args.work_dir).resolve()
    )
    report = {
        "description": (
            "Both models evaluated on the V4 test images whose nearest V2-training "
            "neighbour is farther than dHash 6. This is the only split on which "
            "neither model can score by memorisation."
        ),
        "clean_images": kept,
        "v4_test_images": total,
        "hamming_threshold": NEAR_DUP_HAMMING,
        "imgsz": args.imgsz,
    }
    for label, weights in (("candidate_v4", args.candidate), ("active_v2", args.active)):
        report[label] = {"weights": weights, **metrics(YOLO(weights), data, args.imgsz)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items()
                      if k in ("clean_images", "v4_test_images", "candidate_v4", "active_v2")},
                     indent=2))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
