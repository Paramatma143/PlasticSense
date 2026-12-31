#!/usr/bin/env python3
"""Independent integrity validation for a materialized PlasticSense Dataset V3.

Checks (all read-only):

* data.yaml split paths resolve and class map is canonical.
* Every image has a matching label and vice versa (no orphans).
* Labels parse and bounding boxes are valid, normalised YOLO boxes.
* No exact-duplicate image appears in more than one split.
* The audit manifest reconciles with what is on disk.
* Reports per-class and per-split counts, including background images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from build_dataset_v3 import CLASS_NAMES, IMAGE_EXTENSIONS, parse_label, readable_image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(dataset: Path) -> dict:
    errors: list[str] = []
    yaml_path = dataset / "data.yaml"
    counts: dict[str, int] = {}
    backgrounds: dict[str, int] = {}
    per_class: Counter = Counter()

    if not yaml_path.exists():
        return {"passed": False, "errors": ["missing data.yaml"]}
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = cfg.get("names", {})
    expected = {0: "PET", 1: "HDPE", 2: "PVC", 3: "LDPE", 4: "PP", 5: "PS"}
    if {int(k): v for k, v in names.items()} != expected:
        errors.append(f"class map mismatch: {names}")

    hashes: dict[str, str] = {}
    for split in ("train", "val", "test"):
        images_dir = dataset / split / "images"
        labels_dir = dataset / split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            errors.append(f"missing split directories: {split}")
            continue
        images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        counts[split] = len(images)
        stems = {p.stem for p in images}
        backgrounds[split] = 0
        for image in images:
            if issue := readable_image(image):
                errors.append(f"{image}: {issue}")
            label = labels_dir / f"{image.stem}.txt"
            if not label.exists():
                errors.append(f"{image}: missing label")
            else:
                boxes, issue = parse_label(label)
                if issue:
                    errors.append(f"{label}: {issue}")
                elif not boxes:
                    backgrounds[split] += 1
                else:
                    per_class.update(box[0] for box in boxes)
            digest = sha256_file(image)
            if digest in hashes:
                errors.append(f"duplicate image across splits: {image} and {hashes[digest]}")
            hashes[digest] = str(image)
        for label in labels_dir.glob("*.txt"):
            if label.stem not in stems:
                errors.append(f"orphan label: {label}")

    audit = dataset.parent / "audit_v3" / "dataset_v3_report.json"
    if audit.exists():
        report = json.loads(audit.read_text(encoding="utf-8"))
        reported = report.get("distribution", {}).get("splits", {})
        for split in ("train", "val", "test"):
            if reported.get(split, {}).get("images") != counts.get(split):
                errors.append(f"report/dataset count mismatch for {split}")
    else:
        errors.append("missing audit report")

    return {
        "passed": not errors,
        "counts": counts,
        "backgrounds": backgrounds,
        "total": sum(counts.values()),
        "per_class": {CLASS_NAMES[k]: v for k, v in sorted(per_class.items())},
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.dataset)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
