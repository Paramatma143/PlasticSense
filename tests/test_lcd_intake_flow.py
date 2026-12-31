"""LCD flow tests: validated serial protocol, firmware message contract and
the IR -> processing -> result -> thanks -> welcome lifecycle.

The LCD is physically connected to the ESP32 (16x2 I2C backpack, 0x27).
The firmware owns the display text; the host only sends a validated state
plus the numeric values of a recorded transaction.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml.decision import BoundingBox, Detection, RecyclingDecision
from plasticsense.app import create_app
from plasticsense.hardware.esp32_interface import (
    ESP32SerialController,
    MockESP32Controller,
)
from plasticsense.hardware.lcd import (
    LCD_ERROR_CODES,
    LCD_ERROR_DETECTION,
    LCD_ERROR_ROUTE,
    LCD_ERROR_SAVE,
    LCD_STATE_ERROR,
    LCD_STATE_IDLE,
    LCD_STATE_PROCESSING,
    LCD_STATE_RESULT,
    build_lcd_command,
    parse_lcd_ack,
)
from plasticsense.services.ir_intake import (
    SESSION_IDLE,
    SESSION_STAGED,
    IrIntakeSessionWorker,
    StagedItem,
)
from plasticsense.services.pipeline import IntakePipelineService
from plasticsense.storage.db import StorageManager
from tests.test_esp32_serial import FakeSerial

FIRMWARE_MAIN = Path.home() / "PlasticSense-ESP32" / "src" / "main.cpp"

firmware_present = pytest.mark.skipif(
    not FIRMWARE_MAIN.exists(),
    reason="ESP32 firmware source not present on this machine",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _valid_decision(
    material: str = "HDPE", frame_id: int = 5, confidence: float = 0.636
) -> RecyclingDecision:
    detection = Detection(
        class_id=1,
        class_name=material,
        confidence=confidence,
        bbox=BoundingBox(1, 1, 10, 10),
        is_primary=True,
    )
    return RecyclingDecision(
        status="VALID",
        is_valid=True,
        primary_material=material,
        primary_confidence=confidence,
        primary_detection=detection,
        detections=[detection],
        confidence_threshold=0.35,
        fps=30.0,
        inference_time_ms=10.0,
        frame_id=frame_id,
    )


def _invalid_decision(frame_id: int = 5) -> RecyclingDecision:
    return RecyclingDecision(
        status="INVALID / UNKNOWN",
        is_valid=False,
        primary_material=None,
        primary_confidence=0.0,
        primary_detection=None,
        detections=[],
        confidence_threshold=0.35,
        fps=30.0,
        inference_time_ms=10.0,
        frame_id=frame_id,
    )


class _CameraStub:
    def __init__(self, decisions: List[RecyclingDecision]) -> None:
        self._decisions = list(decisions)
        self.frame_count = 100
        self.is_sample_mode = False
        self.calls = 0
        self._frame = np.zeros((16, 16, 3), dtype=np.uint8)

    def get_current_frame_and_decision(self, requested_frame_id=None):
        self.calls += 1
        index = min(self.calls - 1, len(self._decisions) - 1)
        decision = self._decisions[index]
        self.frame_count = decision.frame_id
        return self._frame, self._frame, decision


class _WeightStub:
    def __init__(self, grams: float = 24.6, available: bool = True) -> None:
        self._grams = grams
        self._available = available

    def get_weight(self, detected_polymer=None):
        from plasticsense.hardware.base import WeightReading

        if not self._available:
            from plasticsense.hardware.base import WeightUnavailableError

            raise WeightUnavailableError("No weight telemetry received yet.")
        return WeightReading(
            weight_grams=self._grams,
            weight_kg=self._grams / 1000.0,
            is_mock=False,
            sensor_connected=True,
            unit="g",
            timestamp=time.time(),
        )

    def is_connected(self) -> bool:
        return self._available

    def get_status(self) -> Dict[str, Any]:
        return {"details": "stub", "mode": "stub"}

    def snapshot(self) -> Dict[str, Any]:
        return {
            "available": self._available,
            "weight_grams": self._grams if self._available else None,
            "age_s": 0.1 if self._available else None,
            "is_mock": False,
            "unit": "g",
            "status_text": "stub",
        }


def _stage(worker: IrIntakeSessionWorker, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pending = worker.get_pending_item()
        if pending is not None:
            return pending
        time.sleep(0.01)
    return None


def _staged(
    material: str = "HDPE", frame_id: int = 800, confidence: float = 0.9
) -> StagedItem:
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    return StagedItem(
        session_id="IRS-TEST0001",
        frame_id=frame_id,
        material=material,
        confidence=confidence,
        decision=_valid_decision(material, frame_id, confidence),
        raw_frame=frame,
        annotated_frame=frame,
        weight_grams=24.6,
        weight_kg=0.0246,
        weight_available=True,
    )


def _pipeline(tmp_path: Path, esp32, weight_provider=None) -> tuple:
    storage = StorageManager(tmp_path / "db.sqlite", auto_seed_demo=False)
    pipeline = IntakePipelineService(
        camera_service=_CameraStub([_valid_decision()]),
        storage_manager=storage,
        weight_provider=weight_provider or _WeightStub(),
        esp32_controller=esp32,
    )
    return pipeline, storage


# ---------------------------------------------------------------------------
# Protocol: command building and validation
# ---------------------------------------------------------------------------
def test_build_lcd_idle_and_processing_commands():
    assert build_lcd_command(LCD_STATE_IDLE) == "LCD:IDLE"
    assert build_lcd_command(LCD_STATE_PROCESSING) == "LCD:PROCESSING"


def test_build_lcd_result_uses_the_actual_transaction_values():
    command = build_lcd_command(
        LCD_STATE_RESULT, weight_grams=24.6, reward_rs=0.72, points=1
    )
    assert command == "LCD:RESULT:24.6:0.72:1"


def test_build_lcd_result_rounds_points_to_an_integer():
    command = build_lcd_command(
        LCD_STATE_RESULT, weight_grams=10.0, reward_rs=0.5, points=0.9
    )
    assert command == "LCD:RESULT:10.0:0.50:1"


@pytest.mark.parametrize("code", LCD_ERROR_CODES)
def test_build_lcd_error_accepts_only_whitelisted_codes(code):
    assert build_lcd_command(LCD_STATE_ERROR, error_code=code) == f"LCD:ERROR:{code}"


def test_build_lcd_error_rejects_free_form_text():
    with pytest.raises(ValueError):
        build_lcd_command(LCD_STATE_ERROR, error_code="rm -rf /")
    with pytest.raises(ValueError):
        build_lcd_command(LCD_STATE_ERROR, error_code="ROUTE FAILED")


def test_build_lcd_rejects_an_unknown_state():
    with pytest.raises(ValueError):
        build_lcd_command("SOMETHING")


def test_build_lcd_idle_and_processing_reject_values():
    with pytest.raises(ValueError):
        build_lcd_command(LCD_STATE_PROCESSING, weight_grams=1.0)


def test_build_lcd_result_requires_all_three_values():
    with pytest.raises(ValueError):
        build_lcd_command(LCD_STATE_RESULT, weight_grams=10.0)
    with pytest.raises(ValueError):
        build_lcd_command(LCD_STATE_RESULT, weight_grams=10.0, reward_rs=1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weight_grams": -1.0, "reward_rs": 1.0, "points": 1},
        {"weight_grams": 99999.0, "reward_rs": 1.0, "points": 1},
        {"weight_grams": float("nan"), "reward_rs": 1.0, "points": 1},
        {"weight_grams": float("inf"), "reward_rs": 1.0, "points": 1},
        {"weight_grams": True, "reward_rs": 1.0, "points": 1},
        {"weight_grams": "10", "reward_rs": 1.0, "points": 1},
        {"weight_grams": 10.0, "reward_rs": -1.0, "points": 1},
        {"weight_grams": 10.0, "reward_rs": 1.0, "points": -1},
        {"weight_grams": 10.0, "reward_rs": 1.0, "points": 10_000_000},
    ],
)
def test_build_lcd_result_rejects_out_of_range_values(kwargs):
    with pytest.raises(ValueError):
        build_lcd_command(LCD_STATE_RESULT, **kwargs)


def test_parse_lcd_ack_accepts_ok_and_error_and_ignores_other_lines():
    assert parse_lcd_ack("LCD_OK:IDLE") == (True, "IDLE")
    assert parse_lcd_ack("LCD_OK:PROCESSING") == (True, "PROCESSING")
    assert parse_lcd_ack("LCD_OK:RESULT:24.6:0.72:1") == (True, "RESULT")
    assert parse_lcd_ack("LCD_OK:ERROR:ROUTE") == (True, "ERROR")
    assert parse_lcd_ack("LCD_ERROR:INVALID_VALUE") == (False, "INVALID_VALUE")
    assert parse_lcd_ack("WEIGHT:12.00 g") is None
    assert parse_lcd_ack("ROUTE_COMPLETE:PET:2") is None
    assert parse_lcd_ack("") is None


# ---------------------------------------------------------------------------
# Controller-level protocol
# ---------------------------------------------------------------------------
def test_mock_controller_records_lcd_updates_separately_from_commands():
    esp = MockESP32Controller()

    assert esp.send_lcd_message(LCD_STATE_PROCESSING) is True
    assert esp.send_lcd_message(
        LCD_STATE_RESULT, weight_grams=24.6, reward_rs=0.72, points=1
    ) is True

    assert [entry["command_string"] for entry in esp.lcd_log] == [
        "LCD:PROCESSING",
        "LCD:RESULT:24.6:0.72:1",
    ]
    # An LCD update is display-only: it must never look like an actuation.
    assert esp.command_log == []
    assert esp.last_lcd_failure is None


def test_mock_controller_refuses_an_invalid_lcd_payload_without_logging():
    esp = MockESP32Controller()

    assert esp.send_lcd_message(LCD_STATE_RESULT, weight_grams=-3.0,
                                reward_rs=1.0, points=1) is False
    assert esp.lcd_log == []
    assert esp.last_lcd_failure


def test_serial_sends_validated_lcd_command_and_waits_for_ack():
    esp = ESP32SerialController(port=None)
    esp.serial_connection = FakeSerial({"LCD:PROCESSING": ["LCD_OK:PROCESSING"]})
    esp._connected = True

    assert esp.send_lcd_message(LCD_STATE_PROCESSING) is True
    assert esp.serial_connection.writes == [b"LCD:PROCESSING\n"]
    assert esp.last_lcd_failure is None


def test_serial_refuses_an_invalid_lcd_payload_without_writing():
    esp = ESP32SerialController(port=None)
    fake = FakeSerial({})
    esp.serial_connection = fake
    esp._connected = True

    assert esp.send_lcd_message(LCD_STATE_ERROR, error_code="hello world") is False
    assert fake.writes == []
    assert esp.last_lcd_failure


def test_serial_reports_a_missing_lcd_ack():
    esp = ESP32SerialController(port=None)
    esp.serial_connection = FakeSerial({})
    esp._connected = True

    assert esp.send_lcd_message(LCD_STATE_IDLE, timeout=0.2) is False
    assert "timeout" in (esp.last_lcd_failure or "")


def test_serial_rejects_a_mismatched_lcd_ack():
    esp = ESP32SerialController(port=None)
    esp.serial_connection = FakeSerial(
        {"LCD:RESULT:10.0:1.00:1": ["LCD_OK:IDLE"]}
    )
    esp._connected = True

    assert esp.send_lcd_message(
        LCD_STATE_RESULT, weight_grams=10.0, reward_rs=1.0, points=1
    ) is False
    assert esp.last_lcd_failure == "LCD_OK:IDLE"


def test_lcd_acknowledgements_reach_a_pending_sender():
    """LCD acks must be treated as command acknowledgements (not telemetry)."""
    esp = ESP32SerialController(port=None)
    with esp._rx_lock:
        esp._ack_pending = True
        esp._ack_event.clear()

    esp._handle_line("LCD_OK:PROCESSING")

    assert esp._ack_event.is_set()
    assert esp._ack_line == "LCD_OK:PROCESSING"


def test_lcd_error_line_is_a_command_acknowledgement():
    esp = ESP32SerialController(port=None)
    with esp._rx_lock:
        esp._ack_pending = True
        esp._ack_event.clear()

    esp._handle_line("LCD_ERROR:INVALID_CODE")

    assert esp._ack_line == "LCD_ERROR:INVALID_CODE"


def test_boot_ir_level_is_not_a_trigger_edge():
    """IR_INIT sets the initial state without starting a session."""
    events: List[bool] = []
    esp = ESP32SerialController(port=None)
    esp.set_ir_callback(events.append)

    esp._handle_line("IR_INIT:0")

    assert events == []
    assert esp.get_ir_state()["object_present"] is True
    assert esp.get_ir_state()["raw_level"] == 0

    # A real edge afterwards still fires exactly once.
    esp._handle_line("NO_OBJECT")
    esp._handle_line("NO_OBJECT")
    assert events == [False]


# ---------------------------------------------------------------------------
# Firmware contract (source-level)
# ---------------------------------------------------------------------------
@firmware_present
def test_firmware_declares_the_full_lcd_flow_messages():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")

    assert '"Hii Welcome to"' in source
    assert '"PlasticSense"' in source
    assert '"Processing......"' in source
    assert '"Please wait..."' in source
    assert '"Process Complete"' in source
    assert '"Weight: %.1f g"' in source
    assert '"Reward: Rs %.2f"' in source
    assert '"Points: %d"' in source
    assert '"Thanks!"' in source
    assert '"Visit Again"' in source
    assert '"Remove item"' in source
    assert '"Please retry"' in source


@firmware_present
def test_firmware_lcd_error_messages_are_concise_and_from_a_whitelist():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")

    for code in ("DETECTION", "WEIGHT", "ROUTE", "SAVE", "BUSY", "TIMEOUT",
                 "UNKNOWN"):
        assert f'"{code}"' in source
    assert '"Error: Route"' in source
    assert "LCD_ERROR:INVALID_CODE" in source
    assert "LCD_ERROR:INVALID_VALUE" in source
    assert "LCD_ERROR:UNKNOWN_STATE" in source


@firmware_present
def test_firmware_lcd_text_fits_the_16_column_display():
    """Every fixed message is written through lcdWrite(...) and must fit."""
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")

    import re

    pairs = re.findall(r'lcdWrite\(\s*"([^"]*)"\s*,\s*"([^"]*)"\s*\)', source)
    assert pairs, "no lcdWrite calls found"
    for line1, line2 in pairs:
        assert len(line1) <= 16, f"LCD line too long: {line1!r}"
        assert len(line2) <= 16, f"LCD line too long: {line2!r}"

    # Error messages returned by lcdErrorLine() must fit as well.
    error_block = source[source.index("const char* lcdErrorLine"):]
    error_block = error_block[: error_block.index("\n}")]
    for text in re.findall(r'return "([^"]*)"', error_block):
        assert len(text) <= 16, f"LCD error line too long: {text!r}"

    # The padded writer guarantees no stale text is left behind.
    assert "lcdPrintRow" in source
    assert "line[i] = ' '" in source
    assert "LCD_COLUMNS = 16" in source
    assert "LCD_ROWS = 2" in source


@firmware_present
def test_firmware_weight_stream_never_overwrites_the_lcd():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")

    assert "lcdShowWeight" not in source
    # The display flow is ticked after serial commands are read, so an LCD
    # refresh can never delay a route acknowledgement.
    assert source.index("readSerialCommands();") < source.index("lcdTick();")


@firmware_present
def test_firmware_welcome_returns_only_when_the_sensor_is_clear():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")

    assert "bool lcdSensorClear()" in source
    assert "digitalRead(IR_PIN) == HIGH" in source
    assert "LCD_STATE_WAITING_CLEAR" in source
    assert "void lcdReturnToIdle()" in source


@firmware_present
def test_firmware_ir_edge_shows_processing_and_never_moves_the_servo():
    """The IR edge may only change the display: actuation lives in ROUTE."""
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")

    ir_block = source[source.index("if (currentIR == LOW) {"):]
    ir_block = ir_block[: ir_block.index("previousIR = currentIR;")]
    assert "lcdShowProcessing();" in ir_block
    assert "moveServoSlowly" not in ir_block
    assert "ROUTE:" not in ir_block

    # Boot publishes the initial level only (no phantom intake session).
    assert 'Serial.printf("IR_INIT:%d\\n", currentIR);' in source
    assert "irInitialised" in source

    # The servo only moves inside the validated ROUTE command handler.
    route_start = source.index('if (strncmp(command, "ROUTE:", 6) == 0)')
    route_block = source[route_start:]
    assert "moveServoSlowly" in route_block


@firmware_present
def test_firmware_lcd_protocol_is_validated():
    source = FIRMWARE_MAIN.read_text(encoding="utf-8")

    assert 'strncmp(command, "LCD:", 4)' in source
    assert "LCD_OK:RESULT:%.1f:%.2f:%d" in source
    assert '"LCD_OK:IDLE"' in source
    assert '"LCD_OK:PROCESSING"' in source
    assert "strtof" in source
    assert "strtol" in source


# ---------------------------------------------------------------------------
# IR lifecycle + LCD (integration)
# ---------------------------------------------------------------------------
@pytest.fixture
def workers():
    created: List[IrIntakeSessionWorker] = []

    def _make(camera, esp32=None, **kwargs) -> IrIntakeSessionWorker:
        worker = IrIntakeSessionWorker(
            camera=camera,
            weight_provider=_WeightStub(),
            esp32_controller=esp32,
            **kwargs,
        )
        worker.start()
        created.append(worker)
        return worker

    yield _make
    for worker in created:
        worker.stop()


def test_ir_trigger_shows_processing_and_never_actuates(workers):
    esp = MockESP32Controller()
    worker = workers(_CameraStub([_valid_decision(frame_id=200)]), esp)

    worker.on_ir_event(True)
    pending = _stage(worker)

    assert pending is not None
    assert [e["command_string"] for e in esp.lcd_log] == ["LCD:PROCESSING"]
    assert esp.command_log == []  # no route command, no servo movement


def test_sensor_changes_during_an_active_session_never_duplicate_it(workers):
    esp = MockESP32Controller()
    worker = workers(_CameraStub([_valid_decision(frame_id=300)]), esp)

    worker.on_ir_event(True)
    pending = _stage(worker)
    assert pending is not None

    # Remove and replace the item while the first item awaits confirmation.
    worker.on_ir_event(False)
    worker.on_ir_event(True)
    worker.on_ir_event(True)

    state = worker.get_state()
    assert state["sessions_started"] == 1
    assert state["triggers_ignored"] == 2
    assert state["session_state"] == SESSION_STAGED
    assert worker.get_pending_item() is pending
    # Exactly one processing message: the session was never restarted.
    assert [e["command_string"] for e in esp.lcd_log] == ["LCD:PROCESSING"]


def test_confirmation_sends_the_actual_result_to_the_lcd(tmp_path: Path):
    esp = MockESP32Controller()
    pipeline, storage = _pipeline(tmp_path, esp)

    result = pipeline.process_current_item(staged=_staged())

    assert result.success is True
    commands = [e["command_string"] for e in esp.lcd_log]
    assert commands[0] == "LCD:PROCESSING"
    assert commands[-1] == (
        f"LCD:RESULT:{result.weight_grams:.1f}:"
        f"{result.reward_amount:.2f}:{int(round(result.reward_points))}"
    )
    # The values on the display are the values that were persisted.
    record = storage.get_recent_history()[0]
    assert record["weight_grams"] == pytest.approx(result.weight_grams)
    assert record["reward_amount"] == pytest.approx(result.reward_amount)
    assert record["points"] == pytest.approx(result.reward_points)


def test_lcd_result_is_sent_only_after_the_record_is_persisted(tmp_path: Path):
    esp = MockESP32Controller()
    pipeline, storage = _pipeline(tmp_path, esp)
    order: List[str] = []

    original_save = storage.log_processed_item
    original_lcd = esp.send_lcd_message

    def save(record):
        order.append("saved")
        return original_save(record)

    def lcd(state, **values):
        if state == LCD_STATE_RESULT:
            order.append("result")
        return original_lcd(state, **values)

    storage.log_processed_item = save
    esp.send_lcd_message = lcd

    result = pipeline.process_current_item(staged=_staged())

    assert result.success is True
    assert order == ["saved", "result"]


def test_rejected_item_shows_zero_reward_and_points_on_the_lcd(tmp_path: Path):
    esp = MockESP32Controller()
    pipeline, storage = _pipeline(tmp_path, esp)

    result = pipeline.process_current_item(staged=_staged(material="HDPE"))
    assert result.success is True
    assert result.is_rejected is False

    # An unclassifiable item is recorded and routed to bin 3 with no reward.
    from plasticsense.services.ir_intake import StagedItem

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    unknown = StagedItem(
        session_id="IRS-UNKNOWN1",
        frame_id=901,
        material="UNKNOWN",
        confidence=0.0,
        decision=_invalid_decision(frame_id=901),
        raw_frame=frame,
        annotated_frame=frame,
    )
    result = pipeline.process_current_item(staged=unknown)

    assert result.success is True
    assert result.is_rejected is True
    assert result.reward_amount == 0.0
    assert result.reward_points == 0.0
    assert esp.lcd_log[-1]["command_string"] == "LCD:RESULT:24.6:0.00:0"


def test_route_failure_shows_an_error_and_records_nothing(tmp_path: Path):
    class _Silent(MockESP32Controller):
        def send_route_command(self, polymer_code, category, bin_id):
            self.last_route_failure = "ERROR:INVALID_BIN_ID"
            return False

    esp = _Silent()
    pipeline, storage = _pipeline(tmp_path, esp)

    with pytest.raises(RuntimeError, match="ROUTE_COMPLETE"):
        pipeline.process_current_item(staged=_staged())

    assert esp.lcd_log[-1]["command_string"] == f"LCD:ERROR:{LCD_ERROR_ROUTE}"
    assert storage.count_records() == 0


def test_weight_failure_shows_an_error_and_sends_no_result(tmp_path: Path):
    esp = MockESP32Controller()
    pipeline, storage = _pipeline(
        tmp_path, esp, weight_provider=_WeightStub(available=False)
    )

    result = pipeline.process_current_item(staged=_staged())

    assert result.success is False
    assert [e["command_string"] for e in esp.lcd_log] == [
        "LCD:PROCESSING",
        "LCD:ERROR:WEIGHT",
    ]
    assert storage.count_records() == 0


def test_detection_timeout_shows_a_detection_error(workers):
    esp = MockESP32Controller()
    worker = workers(
        _CameraStub([_invalid_decision(frame_id=400)]),
        esp,
        detection_timeout=0.2,
        poll_interval=0.01,
    )

    worker.on_ir_event(True)
    # Wait for the session to give up on a detection.
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if worker.get_state()["session_state"] == SESSION_IDLE:
            break
        time.sleep(0.01)

    assert worker.get_state()["session_state"] == SESSION_IDLE
    assert worker.get_state()["sessions_started"] == 1
    assert [e["command_string"] for e in esp.lcd_log] == [
        "LCD:PROCESSING",
        f"LCD:ERROR:{LCD_ERROR_DETECTION}",
    ]
    assert esp.command_log == []


def test_persistence_failure_shows_a_save_error_and_releases_the_lock(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        "plasticsense.storage.db.DB_PATH", tmp_path / "api.sqlite"
    )
    app = create_app()
    esp = app.state.pipeline_service.esp32
    storage = app.state.storage
    before = storage.count_records()

    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    def _current(requested_frame_id=None):
        return frame, frame, _valid_decision(frame_id=7000)

    app.state.camera_service.get_current_frame_and_decision = _current

    original_save = storage.log_processed_item
    calls = {"n": 0}

    def flaky_save(record):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("disk full")
        return original_save(record)

    storage.log_processed_item = flaky_save

    with TestClient(app) as client:
        failed = client.post("/api/intake/process", json={"frame_id": 7000})
        assert failed.status_code == 503
        assert "could not be saved" in failed.json()["detail"]
        assert "already in progress" not in failed.json()["detail"]
        assert esp.lcd_log[-1]["command_string"] == f"LCD:ERROR:{LCD_ERROR_SAVE}"

        retried = client.post("/api/intake/process", json={"frame_id": 7000})

    assert retried.status_code == 200, retried.text
    assert retried.json()["success"] is True
    assert storage.count_records() == before + 1
    assert calls["n"] == 2


def test_repeated_confirmation_does_not_duplicate_records_or_lcd_results(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        "plasticsense.storage.db.DB_PATH", tmp_path / "once.sqlite"
    )
    app = create_app()
    esp = app.state.pipeline_service.esp32
    storage = app.state.storage
    before = storage.count_records()

    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    def _current(requested_frame_id=None):
        return frame, frame, _valid_decision(frame_id=7100)

    app.state.camera_service.get_current_frame_and_decision = _current

    with TestClient(app) as client:
        first = client.post(
            "/api/intake/process", json={"frame_id": 7100, "request_id": "lcd-1"}
        )
        second = client.post(
            "/api/intake/process", json={"frame_id": 7100, "request_id": "lcd-1"}
        )

    assert first.json()["transaction_id"] == second.json()["transaction_id"]
    assert storage.count_records() == before + 1
    assert sum(
        1 for e in esp.lcd_log if e["state"] == LCD_STATE_RESULT
    ) == 1


def test_a_display_problem_never_fails_the_intake(tmp_path: Path):
    class _BrokenLcd(MockESP32Controller):
        def send_lcd_message(self, state, **values):
            raise RuntimeError("I2C bus wedged")

    esp = _BrokenLcd()
    pipeline, storage = _pipeline(tmp_path, esp)

    result = pipeline.process_current_item(staged=_staged())

    assert result.success is True
    assert storage.count_records() == 1
    # Routing still happened even though the display was unavailable.
    assert esp.command_log[0]["command_string"] == "ROUTE:HDPE:2:Mechanical"
