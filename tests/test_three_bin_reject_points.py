"""Three-bin routing, rejected-item handling and the points economy.

The physical machine has exactly three bins:
    1 = chemical, 2 = mechanical, 3 = rejected (manual sort).

These tests lock the contract end to end: routing only ever emits those
three ids, a rejected item is recorded (and earns nothing) instead of being
silently dropped, and points are 1 per rupee, persisted and pushed to the
firmware only after the transaction was written.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from ml.decision import BoundingBox, Detection, RecyclingDecision
from plasticsense.config import (
    BIN_CATEGORIES,
    BIN_CHEMICAL,
    BIN_DEFINITIONS,
    BIN_MECHANICAL,
    BIN_REJECTED,
    LEGACY_BIN_ID_MAP,
    POINTS_PER_RUPEE,
    get_bin_label,
)
from plasticsense.hardware.esp32_interface import MockESP32Controller
from plasticsense.hardware.weight_provider import MockWeightProvider
from plasticsense.services.camera import CameraStreamService
from plasticsense.services.pipeline import IntakePipelineService
from plasticsense.services.reward import RewardCalculator
from plasticsense.services.routing import RoutingEngine
from plasticsense.storage.db import StorageManager

FIRMWARE_MAIN = Path.home() / "PlasticSense-ESP32" / "src" / "main.cpp"
FRONTEND_HTML = Path("plasticsense/templates/index.html")
FRONTEND_JS = Path("plasticsense/static/js/app.js")


# ---------------------------------------------------------------------------
# Protocol parity with the firmware
# ---------------------------------------------------------------------------
# Mirror of the ROUTE validation in ~/PlasticSense-ESP32/src/main.cpp:
#   ROUTE:<polymer>:<bin_id>:<category>
# with a bin id that must be exactly one character, "1", "2" or "3".
_FIRMWARE_BIN_CATEGORY = {"1": "Chemical", "2": "Mechanical", "3": "Rejected"}
_FIRMWARE_KNOWN_POLYMERS = ("PET", "HDPE", "PVC", "LDPE", "PP", "PS")
_FIRMWARE_BIN_POLYMERS = {
    "1": ("PVC", "LDPE", "PS"),
    "2": ("PET", "HDPE", "PP"),
    "3": (),
}


def _firmware_route_check(command: str) -> Tuple[Optional[str], Optional[str]]:
    """Validates a route command the way the firmware does.

    Returns (error, bin_id): error is None when the command is accepted.
    """
    if not command.startswith("ROUTE:"):
        return ("ERROR:UNKNOWN_COMMAND", None)

    parts = command[len("ROUTE:"):].split(":")
    if len(parts) != 3 or not all(parts):
        return ("ERROR:INVALID_ROUTE_FORMAT", None)

    polymer, bin_id, category = parts

    # The bin id must be one of the three physical bins.
    if len(bin_id) != 1 or bin_id < "1" or bin_id > "3":
        return ("ERROR:INVALID_BIN_ID", None)

    if category != _FIRMWARE_BIN_CATEGORY[bin_id]:
        return ("ERROR:BIN_CATEGORY_MISMATCH", None)

    if bin_id != "3" and polymer not in _FIRMWARE_KNOWN_POLYMERS:
        return ("ERROR:UNKNOWN_POLYMER", None)

    if bin_id != "3" and polymer not in _FIRMWARE_BIN_POLYMERS[bin_id]:
        return ("ERROR:BIN_POLYMER_MISMATCH", None)

    return (None, bin_id)


@pytest.mark.parametrize(
    "polymer, expected_bin",
    [
        ("PET", "2"),
        ("HDPE", "2"),
        ("PP", "2"),
        ("PVC", "1"),
        ("LDPE", "1"),
        ("PS", "1"),
    ],
)
def test_host_commands_are_accepted_by_the_firmware_parser(polymer, expected_bin):
    """Every command the host can build passes the firmware's own checks."""
    result = RoutingEngine().determine_route(polymer)
    command = f"ROUTE:{result.polymer_code}:{result.bin_id}:{result.category}"

    error, bin_id = _firmware_route_check(command)

    assert error is None
    assert bin_id == expected_bin


def test_host_reject_command_is_accepted_by_the_firmware_parser():
    result = RoutingEngine().rejected_result()
    command = f"ROUTE:{result.polymer_code}:{result.bin_id}:{result.category}"

    error, bin_id = _firmware_route_check(command)

    assert error is None
    assert bin_id == "3"


@pytest.mark.parametrize(
    "bin_id", ["0", "4", "5", "9", "10", " 1", "BIN_1_PET", "bin_1", "x"]
)
def test_firmware_parser_rejects_every_bin_id_other_than_1_2_3(bin_id):
    error, resolved = _firmware_route_check(f"ROUTE:PET:{bin_id}:Mechanical")

    assert error == "ERROR:INVALID_BIN_ID"
    assert resolved is None


def test_firmware_parser_rejects_an_empty_bin_id():
    """An empty bin id collapses the field list, so the firmware refuses the
    command as malformed instead of routing it."""
    error, resolved = _firmware_route_check("ROUTE:PET::Mechanical")

    assert error is not None
    assert resolved is None


def test_host_never_builds_a_command_the_firmware_would_reject():
    """Whatever the host routes — any polymer, including the reject bin —
    the command is accepted by the firmware and only ever names 1, 2 or 3."""
    engine = RoutingEngine()
    commands = [
        f"ROUTE:{engine.determine_route(p).polymer_code}:"
        f"{engine.determine_route(p).bin_id}:{engine.determine_route(p).category}"
        for p in ("PET", "HDPE", "PP", "PVC", "LDPE", "PS")
    ]
    rejected = engine.rejected_result()
    commands.append(
        f"ROUTE:{rejected.polymer_code}:{rejected.bin_id}:{rejected.category}"
    )

    for command in commands:
        error, bin_id = _firmware_route_check(command)
        assert error is None, command
        assert bin_id in {"1", "2", "3"}


# ---------------------------------------------------------------------------
# Bin registry
# ---------------------------------------------------------------------------
def test_only_three_physical_bins_are_defined():
    assert set(BIN_DEFINITIONS) == {"1", "2", "3"}
    assert BIN_CHEMICAL == "1"
    assert BIN_MECHANICAL == "2"
    assert BIN_REJECTED == "3"


def test_bin_categories_match_bin_definitions():
    assert BIN_CATEGORIES[BIN_CHEMICAL] == "Chemical"
    assert BIN_CATEGORIES[BIN_MECHANICAL] == "Mechanical"
    assert BIN_CATEGORIES[BIN_REJECTED] == "Rejected"


def test_get_bin_label_never_returns_empty():
    for bin_id in ("1", "2", "3"):
        assert get_bin_label(bin_id)


def test_legacy_bin_ids_are_mapped_to_numeric_bins():
    assert LEGACY_BIN_ID_MAP["BIN_PET"] == BIN_MECHANICAL
    assert LEGACY_BIN_ID_MAP["BIN_HDPE"] == BIN_MECHANICAL
    assert LEGACY_BIN_ID_MAP["BIN_PP"] == BIN_MECHANICAL
    assert LEGACY_BIN_ID_MAP["BIN_PVC"] == BIN_CHEMICAL
    assert LEGACY_BIN_ID_MAP["BIN_LDPE"] == BIN_CHEMICAL
    assert LEGACY_BIN_ID_MAP["BIN_PS"] == BIN_CHEMICAL
    # Legacy ids must never be re-emitted.
    for legacy in LEGACY_BIN_ID_MAP:
        assert legacy not in BIN_DEFINITIONS


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "polymer, expected_bin, expected_category",
    [
        ("PET", BIN_MECHANICAL, "Mechanical"),
        ("HDPE", BIN_MECHANICAL, "Mechanical"),
        ("PP", BIN_MECHANICAL, "Mechanical"),
        ("PVC", BIN_CHEMICAL, "Chemical"),
        ("LDPE", BIN_CHEMICAL, "Chemical"),
        ("PS", BIN_CHEMICAL, "Chemical"),
    ],
)
def test_routing_maps_polymer_to_physical_bin(polymer, expected_bin, expected_category):
    result = RoutingEngine().determine_route(polymer)
    assert result.bin_id == expected_bin
    assert result.category == expected_category
    assert result.bin_id in BIN_DEFINITIONS
    assert result.is_rejected is False


def test_routing_unknown_polymer_goes_to_reject_bin():
    result = RoutingEngine().determine_route("UNKNOWN")
    assert result.bin_id == BIN_REJECTED
    assert result.category == "Rejected"
    assert result.is_rejected is True


def test_routing_result_only_ever_emits_three_bins():
    engine = RoutingEngine()
    for polymer in ("PET", "HDPE", "PP", "PVC", "LDPE", "PS", "XYZ", "unknown"):
        assert engine.determine_route(polymer).bin_id in {"1", "2", "3"}


# ---------------------------------------------------------------------------
# Points economy
# ---------------------------------------------------------------------------
def test_one_point_per_rupee():
    assert POINTS_PER_RUPEE == pytest.approx(1.0)
    calc = RewardCalculator()
    reward = calc.calculate_reward("PET", 50.0)
    assert reward.points == pytest.approx(round(reward.amount * POINTS_PER_RUPEE, 2))


def test_points_scale_with_reward():
    calc = RewardCalculator()
    small = calc.calculate_reward("PET", 20.0)
    large = calc.calculate_reward("PET", 200.0)
    assert large.points > small.points
    assert large.points == pytest.approx(round(large.amount * POINTS_PER_RUPEE, 2))


# ---------------------------------------------------------------------------
# Pipeline: rejected item
# ---------------------------------------------------------------------------
def _invalid_decision(frame_id: int = 11) -> RecyclingDecision:
    return RecyclingDecision(
        status="INVALID / UNKNOWN", is_valid=False, primary_material=None,
        primary_confidence=0.0, primary_detection=None, detections=[],
        confidence_threshold=0.60, fps=30.0, inference_time_ms=10.0,
        frame_id=frame_id,
    )


def _valid_hdpe_decision(frame_id: int = 12) -> RecyclingDecision:
    detection = Detection(
        class_id=1, class_name="HDPE", confidence=0.71,
        bbox=BoundingBox(1, 1, 10, 10), is_primary=True,
    )
    return RecyclingDecision(
        status="VALID", is_valid=True, primary_material="HDPE",
        primary_confidence=0.71, primary_detection=detection,
        detections=[detection], confidence_threshold=0.60, fps=30.0,
        inference_time_ms=10.0, frame_id=frame_id,
    )


def _pipeline(tmp_path: Path, decision: RecyclingDecision):
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    class CameraStub:
        def get_current_frame_and_decision(self, requested_frame_id=None):
            return frame, frame, decision

    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=CameraStub(),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=3),
        esp32_controller=esp32,
    )
    return pipeline, storage, esp32


def test_rejected_item_is_routed_to_bin_3_and_earns_nothing(tmp_path: Path):
    pipeline, storage, esp32 = _pipeline(tmp_path, _invalid_decision())

    result = pipeline.process_current_item(frame_id=11)

    assert result.success is True
    assert result.is_rejected is True
    assert result.bin_id == BIN_REJECTED
    assert result.category == "Rejected"
    assert result.reward_amount == 0.0
    assert result.reward_points == 0.0
    # The physical routing really happened.
    assert esp32.command_log[0]["command_string"] == "ROUTE:UNKNOWN:3:Rejected"
    # One REJECTED ledger row, no COMPLETED transaction.
    assert storage.count_records() == 0
    assert storage.count_rejected_records() == 1


def test_rejected_item_is_visible_in_the_history(tmp_path: Path):
    pipeline, storage, _esp32 = _pipeline(tmp_path, _invalid_decision())
    pipeline.process_current_item(frame_id=11)

    history = storage.get_recent_history()
    assert len(history) == 1
    row = history[0]
    assert row["status"] == "REJECTED"
    assert row["is_rejected"] is True
    assert row["bin_id"] == BIN_REJECTED
    assert row["points"] == pytest.approx(0.0)
    assert row["reward_amount"] == pytest.approx(0.0)
    assert row["category_badge_class"] == "badge-rejected"


def test_rejected_items_are_not_counted_as_collected(tmp_path: Path):
    pipeline, storage, _esp32 = _pipeline(tmp_path, _invalid_decision())
    pipeline.process_current_item(frame_id=11)

    summary = storage.get_today_summary()
    assert summary["total_items"] == 0
    assert summary["total_weight_kg"] == pytest.approx(0.0)
    assert summary["rejected_items"] == 1
    assert summary["total_points"] == pytest.approx(0.0)


def test_rejected_item_never_earns_points(tmp_path: Path):
    pipeline, storage, _esp32 = _pipeline(tmp_path, _invalid_decision())
    result = pipeline.process_current_item(frame_id=11)

    assert storage.get_total_points() == pytest.approx(0.0)
    assert result.total_points == pytest.approx(0.0)
    assert result.reward_points == pytest.approx(0.0)


class _StaleFirmwareESP32:
    """Stands in for a device that still runs the pre-three-bin firmware.

    Such a device expects the legacy bin ids (BIN_1_PET, ...) and refuses the
    physical bin numbers with ERROR:INVALID_BIN_ID.
    """

    def __init__(self) -> None:
        self.last_route_failure: Optional[str] = "ERROR:INVALID_BIN_ID"
        self.command_log: List[str] = []

    def is_connected(self) -> bool:
        return True

    def get_status(self) -> Dict[str, Any]:
        return {"mode": "USB Serial", "connected": True, "port": "/dev/ttyUSB1"}

    def send_route_command(self, polymer_code: str, category: str, bin_id: str) -> bool:
        self.command_log.append(f"ROUTE:{polymer_code}:{bin_id}:{category}")
        return False

    def send_points(self, earned_points: float, total_points: float) -> bool:
        return False


def test_stale_device_firmware_error_names_the_remedy_and_saves_nothing(tmp_path: Path):
    """A device running the old firmware must be reported as such — with the
    reflash instruction — and the failed route must not be recorded."""
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    class CameraStub:
        def get_current_frame_and_decision(self, requested_frame_id=None):
            return frame, frame, _valid_hdpe_decision()

    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp32 = _StaleFirmwareESP32()
    pipeline = IntakePipelineService(
        camera_service=CameraStub(),
        storage_manager=storage,
        weight_provider=MockWeightProvider(seed=3),
        esp32_controller=esp32,
    )

    with pytest.raises(RuntimeError) as excinfo:
        pipeline.process_current_item(frame_id=12)

    message = str(excinfo.value)
    assert "ERROR:INVALID_BIN_ID" in message
    assert "Reflash" in message
    assert "pio run -t upload" in message
    # The host still asked for a physical bin number...
    assert esp32.command_log == ["ROUTE:HDPE:2:Mechanical"]
    # ...and the failed route was never saved as a completed transaction.
    assert storage.count_records() == 0
    assert storage.count_rejected_records() == 0


def test_rejected_item_without_a_weight_is_not_recorded(tmp_path: Path):
    """No weight means no proof that an item is present: nothing is routed
    and nothing is written to the ledger."""
    from plasticsense.hardware.weight_provider import SerialTelemetryWeightProvider

    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    class CameraStub:
        def get_current_frame_and_decision(self, requested_frame_id=None):
            return frame, frame, _invalid_decision()

    class _EmptyPlatform:
        def is_connected(self) -> bool:
            return True

        def get_latest_weight(self):
            import time as _time

            return {
                "weight_grams": 0.0,
                "timestamp": _time.time(),
                "age_s": 0.1,
                "fresh": True,
                "seq": 1,
                "rejected_count": 0,
            }

    storage = StorageManager(tmp_path / "plasticsense.db", auto_seed_demo=False)
    esp32 = MockESP32Controller()
    pipeline = IntakePipelineService(
        camera_service=CameraStub(),
        storage_manager=storage,
        weight_provider=SerialTelemetryWeightProvider(_EmptyPlatform()),
        esp32_controller=esp32,
    )

    result = pipeline.process_current_item(frame_id=11)

    assert result.success is False
    assert result.error == "weight_no_load"
    assert storage.count_records() == 0
    assert storage.count_rejected_records() == 0
    assert esp32.command_log == []


# ---------------------------------------------------------------------------
# Pipeline: completed item pushes points after persistence
# ---------------------------------------------------------------------------
def test_completed_item_persists_points_and_pushes_them_to_the_esp32(tmp_path: Path):
    pipeline, storage, esp32 = _pipeline(tmp_path, _valid_hdpe_decision())

    result = pipeline.process_current_item(frame_id=12)

    assert result.success is True
    assert result.is_rejected is False
    assert result.bin_id == BIN_MECHANICAL
    assert result.reward_points == pytest.approx(result.reward_amount * POINTS_PER_RUPEE, abs=0.01)
    assert storage.get_total_points() == pytest.approx(result.reward_points, abs=0.01)

    # The route command goes first, the points push second.
    commands = [entry["command_string"] for entry in esp32.command_log]
    assert commands[0] == "ROUTE:HDPE:2:Mechanical"
    assert commands[1] == f"POINTS:{result.reward_points:.2f}:{result.total_points:.2f}"
    assert result.points_synced is True


def test_points_are_pushed_only_after_the_transaction_exists(tmp_path: Path):
    """The display must never show points for a transaction that was not
    saved, so the push has to happen after the write."""
    pipeline, storage, esp32 = _pipeline(tmp_path, _valid_hdpe_decision())

    seen_points_at_push: List[float] = []

    original = esp32.send_points

    def _tracking_send_points(earned, total):
        seen_points_at_push.append(storage.count_records())
        return original(earned, total)

    esp32.send_points = _tracking_send_points  # type: ignore[method-assign]

    pipeline.process_current_item(frame_id=12)

    assert seen_points_at_push == [1]


# ---------------------------------------------------------------------------
# Storage: legacy migration
# ---------------------------------------------------------------------------
def test_legacy_bin_ids_are_migrated_to_numeric_bins(tmp_path: Path):
    import sqlite3

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE processed_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id TEXT,
            timestamp REAL,
            datetime_str TEXT,
            time_str TEXT,
            polymer_code TEXT,
            polymer_name TEXT,
            confidence REAL,
            confidence_pct TEXT,
            weight_grams REAL,
            weight_kg REAL,
            category TEXT,
            bin_id TEXT,
            reward_amount REAL,
            reward_formatted TEXT,
            is_demo INTEGER,
            status TEXT
        )
    """)
    conn.execute(
        "INSERT INTO processed_items (transaction_id, timestamp, datetime_str, time_str,"
        " polymer_code, polymer_name, confidence, confidence_pct, weight_grams, weight_kg,"
        " category, bin_id, reward_amount, reward_formatted, is_demo, status)"
        " VALUES ('tx-legacy', 1700000000.0, '2023-11-14 22:13:20', '22:13:20',"
        " 'PET', 'PET', 0.9, '90%', 100.0, 0.1, 'Mechanical', 'BIN_1_PET', 5.0, 'Rs.5.00', 0, 'COMPLETED')"
    )
    conn.commit()
    conn.close()

    storage = StorageManager(db_path, auto_seed_demo=False)

    history = storage.get_recent_history()
    assert len(history) == 1
    assert history[0]["bin_id"] == BIN_MECHANICAL
    assert history[0]["bin_label"]
    # Legacy rows are backfilled with the reward they earned.
    assert history[0]["points"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Frontend contract
# ---------------------------------------------------------------------------
def test_frontend_shows_points_and_bin_labels():
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    js = FRONTEND_JS.read_text(encoding="utf-8")

    assert 'id="res-points"' in html
    assert 'id="val-today-points"' in html
    assert "<th>Points</th>" in html
    assert "<th>Bin</th>" in html

    assert "result.reward_points" in js
    assert "result.bin_label" in js
    assert "result.is_rejected" in js


def test_history_table_empty_state_matches_column_count():
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    js = FRONTEND_JS.read_text(encoding="utf-8")

    columns = html.count("<th>")
    assert columns == 9
    assert 'colspan="9"' in js


# ---------------------------------------------------------------------------
# Firmware contract
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not FIRMWARE_MAIN.exists(),
    reason="ESP32 firmware source not present on this machine",
)
def test_firmware_routes_to_the_three_numeric_bins():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert 'BIN_CHEMICAL = 1' in source or "BIN_CHEMICAL  = 1" in source
    assert "ERROR:INVALID_BIN_ID" in source
    assert "ERROR:BIN_CATEGORY_MISMATCH" in source
    assert "ERROR:BIN_POLYMER_MISMATCH" in source
    # Legacy string bin ids must be gone from the firmware.
    assert "BIN_PET" not in source


@pytest.mark.skipif(
    not FIRMWARE_MAIN.exists(),
    reason="ESP32 firmware source not present on this machine",
)
def test_firmware_accepts_only_the_numeric_bin_ids():
    """The firmware parses the bin id as a single character in '1'..'3'."""
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert "strlen(binId) != 1" in source
    assert "binId[0] < '1'" in source
    assert "binId[0] > '3'" in source
    # The legacy string ids must not be accepted any more.
    assert "BIN_PET" not in source


@pytest.mark.skipif(
    not FIRMWARE_MAIN.exists(),
    reason="ESP32 firmware source not present on this machine",
)
def test_firmware_accepts_the_points_command():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert 'strncmp(command, "POINTS:", 7)' in source
    assert "POINTS_COMPLETE" in source


@pytest.mark.skipif(
    not FIRMWARE_MAIN.exists(),
    reason="ESP32 firmware source not present on this machine",
)
def test_firmware_persists_the_tare_offset_in_nvs():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert "NVS_KEY_OFFSET" in source
    assert "persistTareOffset" in source
    assert "restoreTareOffset" in source
    assert "TARE_RESTORED" in source
    # A saved tare is verified, never silently re-taken.
    assert "PLATFORM_NOT_ZERO" in source


@pytest.mark.skipif(
    not FIRMWARE_MAIN.exists(),
    reason="ESP32 firmware source not present on this machine",
)
def test_firmware_lcd_is_enabled_and_address_verified():
    """The LCD is physically connected, so it is enabled — but only after the
    firmware confirms an I2C device answers on the configured bus."""
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")
    assert "LCD_ENABLED" in source
    assert "constexpr bool LCD_ENABLED = true" in source
    assert "LCD_I2C_ADDRESS = 0x27" in source
    assert "LCD_I2C_ADDRESS_ALT = 0x3F" in source
    assert "lcdProbeAddress" in source
    assert "LCD_READY:0x%02X" in source
    assert "LCD_ABSENT" in source
    # Never claim a display that did not answer on the bus.
    assert "lcdReady = true;" in source
