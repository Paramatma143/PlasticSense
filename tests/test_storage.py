"""
Unit tests for PlasticSense SQLite Storage Layer.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pytest
from plasticsense.storage.db import ProcessedItemRecord, StorageManager


@pytest.fixture
def temp_storage():
    """Provides an isolated StorageManager in a temporary directory with demo seeding disabled."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_plasticsense.db"
        storage = StorageManager(db_path=db_path, auto_seed_demo=False)
        yield storage


def test_empty_database_state(temp_storage):
    """Verifies that an empty database cleanly returns 0 for all totals and metrics."""
    assert temp_storage.count_records() == 0

    summary = temp_storage.get_today_summary()
    assert summary["total_items"] == 0
    assert summary["total_weight_kg"] == 0.0
    assert summary["total_reward"] == 0.0
    assert summary["mechanical_weight_kg"] == 0.0
    assert summary["chemical_weight_kg"] == 0.0

    poly_dist = temp_storage.get_polymer_distribution()
    assert poly_dist["counts"] == [0, 0, 0, 0, 0, 0]
    assert poly_dist["weights_kg"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    cat_dist = temp_storage.get_category_distribution()
    assert cat_dist["counts"] == [0, 0]
    assert cat_dist["weights_kg"] == [0.0, 0.0]

    history = temp_storage.get_recent_history()
    assert len(history) == 0


def test_single_source_of_truth_single_item(temp_storage):
    """
    Verifies that logging one item accurately updates all dashboard aggregates
    strictly from the record itself.
    """
    rec = ProcessedItemRecord(
        transaction_id="TXN-TEST-PET-001",
        timestamp=time.time(),
        datetime_str="2026-08-28 04:52:10",
        time_str="04:52",
        polymer_code="PET",
        polymer_name="Polyethylene Terephthalate",
        confidence=0.877,
        confidence_pct="87.7%",
        weight_grams=24.6,
        weight_kg=0.0246,
        category="Mechanical",
        bin_id="2",
        reward_amount=1.23,
        reward_formatted="₹1.23",
        is_demo=0,
        status="COMPLETED",
        notes="Test transaction",
    )
    inserted_id = temp_storage.log_processed_item(rec)
    assert inserted_id > 0
    assert temp_storage.count_records() == 1

    # Check Today's Summary
    summary = temp_storage.get_today_summary()
    assert summary["total_items"] == 1
    assert summary["total_weight_kg"] == 0.025
    assert summary["total_reward"] == 1.23
    assert summary["mechanical_weight_kg"] == 0.025
    assert summary["chemical_weight_kg"] == 0.0

    # Check Polymer Distribution
    poly_dist = temp_storage.get_polymer_distribution()
    pet_idx = poly_dist["labels"].index("PET")
    assert poly_dist["counts"][pet_idx] == 1
    assert poly_dist["weights_kg"][pet_idx] == 0.025
    assert sum(poly_dist["counts"]) == 1

    # Check Category Distribution
    cat_dist = temp_storage.get_category_distribution()
    assert cat_dist["counts"] == [1, 0]
    assert cat_dist["weights_kg"] == [0.025, 0.0]

    # Check Recent History
    history = temp_storage.get_recent_history(limit=10)
    assert len(history) == 1
    h0 = history[0]
    assert h0["transaction_id"] == "TXN-TEST-PET-001"
    assert h0["polymer_code"] == "PET"
    assert h0["confidence_pct"] == "87.7%"
    assert h0["weight_display"] == "24.6 g"
    assert h0["category"] == "Mechanical"
    assert h0["reward_formatted"] == "₹1.23"
    assert h0["status"] == "COMPLETED"


def test_duplicate_prevention(temp_storage):
    """Verifies that inserting the same transaction_id does not create a duplicate."""
    rec = ProcessedItemRecord(
        transaction_id="TXN-DUP-001",
        timestamp=time.time(),
        polymer_code="HDPE",
        confidence=0.92,
        weight_grams=45.0,
        weight_kg=0.045,
        category="Mechanical",
        reward_amount=1.86,
        status="COMPLETED",
    )
    id1 = temp_storage.log_processed_item(rec)
    id2 = temp_storage.log_processed_item(rec)
    assert id1 == id2
    assert temp_storage.count_records() == 1


def test_clear_and_seed_demo_records(temp_storage):
    """Verifies clearing records to 0 and seeding deterministic demo records."""
    # Seed
    count = temp_storage.seed_deterministic_demo_if_empty(force=True)
    assert count > 0
    assert temp_storage.count_records() == count

    # Clear
    deleted = temp_storage.clear_all_records()
    assert deleted == count
    assert temp_storage.count_records() == 0
