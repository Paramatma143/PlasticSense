#!/usr/bin/env python3
"""Independent integrity validation for a completed PlasticSense Dataset V2."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from build_dataset_v2 import CLASS_NAMES, IMAGE_EXTENSIONS, parse_label, readable_image, sha256_file

def validate(dataset: Path) -> dict:
    errors, hashes, counts = [], {}, {}
    expected = "path: " + str(dataset)
    yaml = dataset / "data.yaml"
    if not yaml.exists(): errors.append("missing data.yaml")
    elif expected not in yaml.read_text(encoding="utf-8"): errors.append("data.yaml path mismatch")
    for split in ("train", "val", "test"):
        images, labels = dataset / split / "images", dataset / split / "labels"
        if not images.is_dir() or not labels.is_dir(): errors.append(f"missing split directories: {split}"); continue
        image_paths = [p for p in sorted(images.iterdir()) if p.suffix.lower() in IMAGE_EXTENSIONS]
        counts[split] = len(image_paths)
        stems = {p.stem for p in image_paths}
        for image in image_paths:
            if issue := readable_image(image): errors.append(f"{image}: {issue}")
            label = labels / f"{image.stem}.txt"
            if not label.exists(): errors.append(f"{image}: missing label")
            else:
                _, issue = parse_label(label)
                if issue: errors.append(f"{label}: {issue}")
            digest = sha256_file(image)
            if digest in hashes: errors.append(f"duplicate image across splits/files: {image} and {hashes[digest]}")
            hashes[digest] = image
        for label in labels.glob("*.txt"):
            if label.stem not in stems: errors.append(f"orphan label: {label}")
    audit = dataset.parent / "audit_v2" / "dataset_v2_report.json"
    if not audit.exists(): errors.append("missing audit report")
    else:
        report = json.loads(audit.read_text(encoding="utf-8"))
        reported = report["distribution"]["splits"]
        if any(reported.get(split, {}).get("images") != counts.get(split) for split in ("train", "val", "test")): errors.append("report split counts do not reconcile")
    return {"passed": not errors, "counts": counts, "total": sum(counts.values()), "errors": errors}

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--dataset", type=Path, required=True); args = parser.parse_args()
    result = validate(args.dataset); print(json.dumps(result, indent=2)); return 0 if result["passed"] else 1
if __name__ == "__main__": raise SystemExit(main())
