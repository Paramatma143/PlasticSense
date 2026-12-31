"""
Unit Tests for Dataset Cleaning & Quarantine Review Pipeline.
"""

import csv
import json
import shutil
import tempfile
from pathlib import Path

import pytest
from PIL import Image

from ml.scripts.review_pipeline import (
    analyze_dataset_for_quarantine,
    export_csv_summary,
    load_all_master_annotations,
)


@pytest.fixture(scope="module")
def mock_review_workspace():
    temp_dir = tempfile.mkdtemp(prefix="mock_review_")
    ws = Path(temp_dir)
    images_dir = ws / "images"
    labels_dir = ws / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean image
    img1 = Image.new("RGB", (400, 400), color=(100, 100, 100))
    img1.save(images_dir / "clean_001.jpg")
    with open(labels_dir / "clean_001.txt", "w") as f:
        f.write("0 0.5 0.5 0.5 0.5\n")

    # 2. Known suspected label error
    img2 = Image.new("RGB", (400, 400), color=(100, 100, 100))
    img2.save(images_dir / "cf86b9080cdfb57e051e93_sample.jpg")
    with open(labels_dir / "cf86b9080cdfb57e051e93_sample.txt", "w") as f:
        f.write("0 0.5 0.5 0.8 0.8\n")

    # 3. Tiny box (< 0.004 area)
    img3 = Image.new("RGB", (400, 400), color=(100, 100, 100))
    img3.save(images_dir / "tiny_box_001.jpg")
    with open(labels_dir / "tiny_box_001.txt", "w") as f:
        f.write("1 0.5 0.5 0.03 0.03\n")  # w*h = 0.0009 < 0.004

    # 4. Oversized box (> 0.97 area)
    img4 = Image.new("RGB", (400, 400), color=(100, 100, 100))
    img4.save(images_dir / "oversized_001.jpg")
    with open(labels_dir / "oversized_001.txt", "w") as f:
        f.write("2 0.5 0.5 0.99 0.99\n")  # w*h = 0.98 > 0.97

    # 5. Extreme aspect ratio (w/h > 10)
    img5 = Image.new("RGB", (400, 400), color=(100, 100, 100))
    img5.save(images_dir / "extreme_ar_001.jpg")
    with open(labels_dir / "extreme_ar_001.txt", "w") as f:
        f.write("2 0.5 0.5 0.90 0.05\n")  # w/h = 18 > 10

    # 6. Clutter (>= 8 boxes)
    img6 = Image.new("RGB", (400, 400), color=(100, 100, 100))
    img6.save(images_dir / "clutter_001.jpg")
    with open(labels_dir / "clutter_001.txt", "w") as f:
        for idx in range(8):
            f.write(f"3 0.5 0.5 0.2 0.2\n")

    yield {
        "ws": ws,
        "images_dir": images_dir,
        "labels_dir": labels_dir,
    }

    shutil.rmtree(temp_dir, ignore_errors=True)


def test_analyze_dataset_for_quarantine(mock_review_workspace):
    images_dir = mock_review_workspace["images_dir"]
    labels_dir = mock_review_workspace["labels_dir"]

    flagged_list, stats = analyze_dataset_for_quarantine(
        master_images_dir=images_dir,
        master_labels_dir=labels_dir,
        tiny_area_threshold=0.004,
        oversized_area_threshold=0.97,
        clutter_threshold=8,
    )

    # 6 total images, 1 clean, 5 flagged
    assert stats["dataset_totals"]["total_images_in_master"] == 6
    assert stats["flagged_totals"]["total_flagged_images"] == 5

    # Check category detections
    assert stats["images_per_category"]["suspected_label_errors"] == 1
    assert stats["images_per_category"]["tiny_boxes"] == 1
    assert stats["images_per_category"]["oversized_boxes"] == 1
    assert stats["images_per_category"]["extreme_aspect_ratios"] == 1
    assert stats["images_per_category"]["high_density_clutter"] == 1


def test_export_csv_summary(mock_review_workspace):
    images_dir = mock_review_workspace["images_dir"]
    labels_dir = mock_review_workspace["labels_dir"]
    csv_file = mock_review_workspace["ws"] / "test_summary.csv"

    flagged_list, _ = analyze_dataset_for_quarantine(images_dir, labels_dir)
    export_csv_summary(flagged_list, csv_file)

    assert csv_file.exists()
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        # Header + 5 flagged rows
        assert len(reader) == 6
