"""
Unit & Integration Tests for Conservative Cleaning & Candidate Dataset Generation.
"""

import shutil
import tempfile
from pathlib import Path

import pytest
from PIL import Image

from ml.scripts.clean_dataset import (
    apply_conservative_cleaning,
    compute_sha256,
    split_candidate_dataset,
)


@pytest.fixture(scope="module")
def mock_clean_workspace():
    temp_dir = tempfile.mkdtemp(prefix="mock_clean_")
    ws = Path(temp_dir)
    master_dir = ws / "master"
    candidate_dir = ws / "candidate"
    quarantine_dir = ws / "quarantine"
    dataset_root = ws / "splits"

    master_imgs = master_dir / "images"
    master_lbls = master_dir / "labels"
    master_imgs.mkdir(parents=True, exist_ok=True)
    master_lbls.mkdir(parents=True, exist_ok=True)

    # 1. Add 18 clean images across classes 0-5
    for i in range(18):
        cls_id = i % 6
        img = Image.new("RGB", (300, 300), color=(60 + i * 5, 80, 100))
        p_img = master_imgs / f"clean_sample_{i:03d}.jpg"
        img.save(p_img)
        with open(master_lbls / f"clean_sample_{i:03d}.txt", "w") as f:
            f.write(f"{cls_id} 0.5 0.5 0.4 0.4\n")

    # 2. Add 1 suspected label error image (prefix: cf86b9080cdfb57e051e93)
    img_err = Image.new("RGB", (300, 300), color=(150, 50, 50))
    p_err = master_imgs / "cf86b9080cdfb57e051e93_test.jpg"
    img_err.save(p_err)
    with open(master_lbls / "cf86b9080cdfb57e051e93_test.txt", "w") as f:
        f.write("0 0.5 0.5 0.8 0.8\n")

    # 3. Add 1 ambiguous cutlery image (prefix: fc8cfc38)
    img_cut = Image.new("RGB", (300, 300), color=(200, 200, 200))
    p_cut = master_imgs / "fc8cfc38_spoon_test.jpg"
    img_cut.save(p_cut)
    with open(master_lbls / "fc8cfc38_spoon_test.txt", "w") as f:
        f.write("5 0.5 0.5 0.6 0.2\n")

    yield {
        "ws": ws,
        "master_dir": master_dir,
        "candidate_dir": candidate_dir,
        "quarantine_dir": quarantine_dir,
        "dataset_root": dataset_root,
    }

    shutil.rmtree(temp_dir, ignore_errors=True)


def test_conservative_cleaning_quarantine_isolation(mock_clean_workspace):
    master_dir = mock_clean_workspace["master_dir"]
    candidate_dir = mock_clean_workspace["candidate_dir"]
    quarantine_dir = mock_clean_workspace["quarantine_dir"]

    results = apply_conservative_cleaning(
        master_dir=master_dir,
        candidate_dir=candidate_dir,
        quarantine_dir=quarantine_dir,
    )

    assert results["master_total_images"] == 20
    assert results["candidate_total_images"] == 18
    assert results["quarantined_summary"]["total_excluded_images"] == 2
    assert results["quarantined_summary"]["label_errors_quarantined"] == 1
    assert results["quarantined_summary"]["ambiguous_cutlery_quarantined"] == 1

    # Check candidate directory contains exactly 18 images
    cand_imgs = list((candidate_dir / "images").glob("*.jpg"))
    cand_lbls = list((candidate_dir / "labels").glob("*.txt"))
    assert len(cand_imgs) == 18
    assert len(cand_lbls) == 18

    # Check quarantine directories exist
    err_imgs = list((quarantine_dir / "label_errors" / "images").glob("*.jpg"))
    cut_imgs = list((quarantine_dir / "ambiguous_cutlery" / "images").glob("*.jpg"))
    assert len(err_imgs) == 1
    assert len(cut_imgs) == 1


def test_split_candidate_and_leakage_verification(mock_clean_workspace):
    candidate_dir = mock_clean_workspace["candidate_dir"]
    dataset_root = mock_clean_workspace["dataset_root"]

    split_res, zero_duplicates = split_candidate_dataset(
        candidate_dir=candidate_dir,
        dataset_root=dataset_root,
        train_ratio=0.70,
        val_ratio=0.20,
        test_ratio=0.10,
        seed=42,
    )

    assert zero_duplicates is True
    leak = split_res["leakage_verification"]
    assert leak["train_val_duplicate_count"] == 0
    assert leak["train_test_duplicate_count"] == 0
    assert leak["val_test_duplicate_count"] == 0

    splits = split_res["splits"]
    assert (
        splits["train"]["total_images"]
        + splits["val"]["total_images"]
        + splits["test"]["total_images"]
    ) == 18
