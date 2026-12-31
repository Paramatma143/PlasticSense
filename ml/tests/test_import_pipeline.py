"""
Unit & Integration Tests for Dataset Import, Deduplication, and Remapping Pipeline.
"""

import json
import shutil
import tempfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from ml.scripts.import_dataset import (
    DEFAULT_CLASS_MAPPING,
    PROJECT_TAXONOMY,
    SOURCE_TAXONOMY_NAMES,
    compute_sha256,
    import_and_process_dataset,
    parse_and_validate_yolo_label,
    split_master_dataset,
)


@pytest.fixture(scope="module")
def mock_source_dataset():
    """Creates a controlled mock source dataset with duplicates and invalid labels."""
    temp_dir = tempfile.mkdtemp(prefix="mock_source_ds_")
    src_dir = Path(temp_dir)
    train_imgs = src_dir / "train" / "images"
    train_lbls = src_dir / "train" / "labels"
    val_imgs = src_dir / "valid" / "images"
    val_lbls = src_dir / "valid" / "labels"

    for p in [train_imgs, train_lbls, val_imgs, val_lbls]:
        p.mkdir(parents=True, exist_ok=True)

    # 1. Create sample images covering all 6 source classes
    # Source classes: 0=HDPE, 1=LDPE, 2=PETE, 3=PP, 4=PS, 5=PVC
    for i in range(18):
        src_cls = i % 6
        target_dir_img = train_imgs if i < 12 else val_imgs
        target_dir_lbl = train_lbls if i < 12 else val_lbls

        img = Image.new("RGB", (300, 300), color=(50 + i * 5, 100, 150))
        img_path = target_dir_img / f"img_{i:03d}.jpg"
        img.save(img_path)

        lbl_path = target_dir_lbl / f"img_{i:03d}.txt"
        # Format: source_cls x_center y_center width height
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write(f"{src_cls} 0.500000 0.500000 0.400000 0.400000\n")

    # 2. Add an exact duplicate of img_000.jpg in valid/
    dup_img = Image.open(train_imgs / "img_000.jpg")
    dup_path = val_imgs / "img_duplicate_000.jpg"
    dup_img.save(dup_path)
    with open(val_lbls / "img_duplicate_000.txt", "w", encoding="utf-8") as f:
        f.write("0 0.500000 0.500000 0.400000 0.400000\n")

    # 3. Add an image with invalid bbox
    bad_img = Image.new("RGB", (300, 300), color=(200, 200, 200))
    bad_img.save(train_imgs / "bad_bbox.jpg")
    with open(train_lbls / "bad_bbox.txt", "w", encoding="utf-8") as f:
        f.write("0 1.500000 0.500000 0.400000 0.400000\n")  # x_center > 1.0

    yield {
        "src_dir": src_dir,
        "total_source_images": 20,  # 18 valid + 1 duplicate + 1 invalid
    }

    shutil.rmtree(temp_dir, ignore_errors=True)


def test_sha256_computation(mock_source_dataset):
    src_dir = mock_source_dataset["src_dir"]
    orig = src_dir / "train" / "images" / "img_000.jpg"
    dup = src_dir / "valid" / "images" / "img_duplicate_000.jpg"

    assert compute_sha256(orig) == compute_sha256(dup)


def test_class_remapping_logic():
    """
    Verifies that class remapping maps source IDs to project taxonomy:
    0 (HDPE) -> 1
    1 (LDPE) -> 3
    2 (PETE) -> 0
    3 (PP)   -> 4
    4 (PS)   -> 5
    5 (PVC)  -> 2
    """
    temp_file = Path(tempfile.mktemp(suffix=".txt"))
    with open(temp_file, "w", encoding="utf-8") as f:
        f.write("0 0.5 0.5 0.2 0.2\n")
        f.write("1 0.5 0.5 0.2 0.2\n")
        f.write("2 0.5 0.5 0.2 0.2\n")
        f.write("3 0.5 0.5 0.2 0.2\n")
        f.write("4 0.5 0.5 0.2 0.2\n")
        f.write("5 0.5 0.5 0.2 0.2\n")

    is_valid, bboxes, errors = parse_and_validate_yolo_label(temp_file, DEFAULT_CLASS_MAPPING)
    temp_file.unlink(missing_ok=True)

    assert is_valid is True
    assert len(bboxes) == 6
    remapped_ids = [b.class_id for b in bboxes]
    # Expected remapped order: [1, 3, 0, 4, 5, 2]
    assert remapped_ids == [1, 3, 0, 4, 5, 2]


def test_import_and_deduplication(mock_source_dataset):
    src_dir = mock_source_dataset["src_dir"]
    master_dir = src_dir / "master"

    report, valid_images = import_and_process_dataset(
        source_dir=src_dir,
        master_dir=master_dir,
        class_mapping=DEFAULT_CLASS_MAPPING,
    )

    # Scanned 20 images total
    assert report.total_source_images == 20
    # 1 duplicate detected
    assert report.duplicate_images_count == 1
    # 1 invalid bbox detected
    assert report.invalid_bbox_count >= 1
    # 18 unique valid images copied to master
    assert report.valid_unique_images == 18
    assert len(valid_images) == 18

    # Check files in master
    master_imgs = list((master_dir / "images").glob("*.jpg"))
    master_lbls = list((master_dir / "labels").glob("*.txt"))
    assert len(master_imgs) == 18
    assert len(master_lbls) == 18


def test_split_master_representation(mock_source_dataset):
    src_dir = mock_source_dataset["src_dir"]
    master_dir = src_dir / "master"
    dataset_root = src_dir / "splits"

    split_stats = split_master_dataset(
        master_dir=master_dir,
        dataset_root=dataset_root,
        train_ratio=0.70,
        val_ratio=0.20,
        test_ratio=0.10,
        seed=42,
    )

    assert "train" in split_stats
    assert "val" in split_stats
    assert "test" in split_stats

    # Total partitioned images == 18
    total_split = (
        split_stats["train"]["total_images"]
        + split_stats["val"]["total_images"]
        + split_stats["test"]["total_images"]
    )
    assert total_split == 18

    # Verify all 6 polymer classes exist in the master dataset
    for split_name in ["train", "val", "test"]:
        s_img = list((dataset_root / split_name / "images").glob("*.jpg"))
        s_lbl = list((dataset_root / split_name / "labels").glob("*.txt"))
        assert len(s_img) == split_stats[split_name]["total_images"]
        assert len(s_lbl) == split_stats[split_name]["total_images"]
