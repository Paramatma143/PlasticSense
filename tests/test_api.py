"""
Integration and API tests for PlasticSense FastAPI Endpoints.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from plasticsense.app import create_app


@pytest.fixture(scope="module")
def client():
    """Initializes a FastAPI test client with mocked camera/test mode."""
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client
    if hasattr(app.state, "camera_service"):
        app.state.camera_service.close()


def test_index_dashboard_page(client):
    """Verifies that the main HTML dashboard template is served."""
    response = client.get("/")
    assert response.status_code == 200
    assert "PlasticSense" in response.text
    assert "INPUT PLASTIC WASTE" in response.text
    assert "chart-polymer-dist" in response.text


def test_api_system_status(client):
    """Verifies system status endpoint returns all 4 subsystems."""
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()

    assert "camera" in data
    assert "yolo11s" in data
    assert "load_cell" in data
    assert "esp32" in data
    assert data["load_cell"]["status"] == "Not Connected"
    assert data["esp32"]["status"] == "Not Connected"
    assert data["yolo11s"]["status"] == "Ready"


def test_api_dashboard_telemetry(client):
    """Verifies aggregate dashboard API endpoint."""
    response = client.get("/api/dashboard")
    assert response.status_code == 200
    data = response.json()

    assert "summary" in data
    assert "charts" in data
    assert "history" in data
    assert "status" in data

    # Verify summary fields
    summary = data["summary"]
    assert "total_weight_kg" in summary
    assert "total_reward" in summary
    assert "mechanical_weight_kg" in summary
    assert "chemical_weight_kg" in summary

    # Verify 3 charts
    charts = data["charts"]
    assert "polymer_distribution" in charts
    assert "category_distribution" in charts
    assert "seven_day_trend" in charts


def test_api_history_records(client):
    """Verifies history endpoint."""
    response = client.get("/api/history?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert "history" in data
    assert len(data["history"]) <= 5


def test_api_sample_images(client):
    """Verifies sample images listing for demo mode."""
    response = client.get("/api/sample-images")
    assert response.status_code == 200
    data = response.json()
    assert "images" in data


def test_api_confidence_update(client):
    """Verifies dynamic confidence threshold adjustment."""
    response = client.post("/api/settings/confidence", json={"confidence": 0.70})
    assert response.status_code == 200
    data = response.json()
    assert data["confidence"] == 0.70


def test_api_intake_process_workflow(client):
    """Verifies executing single-item intake workflow."""
    response = client.post("/api/intake/process")
    assert response.status_code == 200
    data = response.json()
    assert "success" in data
    assert "status_message" in data
    assert "steps" in data


def test_api_intake_process_accepts_frame_id_body(client):
    """The intake endpoint accepts the confirmed frame_id so the pipeline can
    consume the exact displayed frame + decision."""
    response = client.post("/api/intake/process", json={"frame_id": 123})
    assert response.status_code == 200
    data = response.json()
    assert "success" in data
    assert "status_message" in data


def test_api_intake_process_accepts_empty_json_body(client):
    response = client.post("/api/intake/process", json={})
    assert response.status_code == 200
    assert "success" in response.json()


def test_api_live_detection_includes_weight_state(client):
    """/api/live-detection must carry the live weight snapshot in both valid
    and invalid branches so the UI can render real/demo/unavailable honestly."""
    response = client.get("/api/live-detection")
    assert response.status_code == 200
    data = response.json()

    assert "weight" in data
    weight = data["weight"]
    for key in ("available", "weight_grams", "age_s", "is_mock", "status_text", "unit"):
        assert key in weight
    # Test app runs in ESP32 mock mode => auto weight mode => honest demo flag.
    assert weight["is_mock"] is True
    assert "Demo" in weight["status_text"]


def test_api_weight_tare_unavailable_in_mock_mode(client):
    """Tare against a physical scale must 503 when no serial controller exists,
    never pretend to re-zero a mock."""
    response = client.post("/api/weight/tare")
    assert response.status_code == 503
    assert "Mock" in response.json()["detail"]


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("ERROR:HX711_NOT_READY", "HX711_NOT_READY"),
        ("ERROR:TARE_UNSTABLE", "TARE_UNSTABLE"),
        ("ERROR:TARE_FAILED:1.23", "TARE_FAILED:1.23"),
    ],
)
def test_tare_failure_detail_preserves_the_firmware_error(reason, expected):
    """The API must surface the actual HX711 error, not a generic no-ack text."""
    from plasticsense.app import _format_tare_failure

    detail = _format_tare_failure(reason)

    assert expected in detail
    assert "no TARE_COMPLETE acknowledgement" not in detail


def test_tare_failure_detail_explains_timeouts_and_connection_loss():
    from plasticsense.app import _format_tare_failure

    timeout = _format_tare_failure("TIMEOUT")
    disconnected = _format_tare_failure("NOT_CONNECTED")
    comms = _format_tare_failure("COMMUNICATION_ERROR")

    assert "timed out" in timeout.lower()
    assert "not connected" in disconnected.lower()
    assert "communication" in comms.lower()


def test_tare_failure_detail_keeps_generic_fallback():
    from plasticsense.app import _format_tare_failure

    detail = _format_tare_failure(None)

    assert "no TARE_COMPLETE acknowledgement" in detail


def test_api_calibration_unavailable_in_mock_mode(client):
    """Calibration read/write must refuse to pretend in mock mode."""
    read = client.get("/api/weight/calibration")
    assert read.status_code == 503
    assert "Mock" in read.json()["detail"]

    write = client.post("/api/weight/calibration", json={"factor": -421.56})
    assert write.status_code == 503
    assert "Mock" in write.json()["detail"]


def test_api_reset_demo_data(client):
    """Verifies refreshing demo database."""
    response = client.post("/api/storage/reset-demo")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "reset_success"


def test_index_renders_the_actual_operating_threshold(client):
    import re

    runtime_threshold = client.app.state.camera_service.conf_threshold
    match = re.search(
        r'id="conf-val-label" class="badge-conf">([0-9.]+)<', client.get("/").text
    )
    assert match is not None
    assert float(match.group(1)) == round(runtime_threshold, 2)
