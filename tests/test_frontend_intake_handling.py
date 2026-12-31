"""Frontend intake response-handling contract checks.

The intake UI must (a) send the confirmed live-detection frame_id so the
backend processes a consistent frame + decision, and (b) surface the actual
backend error instead of masking it behind the generic
'Could not validate plastic item' fallback.
"""

from __future__ import annotations

from pathlib import Path

APP_JS = (Path(__file__).resolve().parent.parent / "plasticsense" / "static" / "js" / "app.js").read_text(encoding="utf-8")


def test_frontend_sends_confirmed_frame_id_with_intake_request():
    assert "'/api/intake/process'" in APP_JS
    assert "frame_id: state.lastDetectionFrameId" in APP_JS
    # The frame_id is captured from the live-detection poll payload.
    assert "decision.frame_id" in APP_JS


def test_frontend_checks_http_status_and_surfaces_backend_detail():
    assert "if (!res.ok)" in APP_JS
    assert "result.detail" in APP_JS
    assert "Intake failed:" in APP_JS


def test_frontend_fallback_message_is_last_resort_only():
    # The generic message remains only as the final fallback when the backend
    # provides no status_message at all.
    assert "|| 'Could not validate plastic item'" in APP_JS
    assert "result.status_message" in APP_JS


def test_frontend_logs_intake_response_and_errors():
    assert "INTAKE RESPONSE:" in APP_JS
    assert "console.error('Intake request failed:'" in APP_JS
    assert "console.error('Error executing intake processing:'" in APP_JS


TEMPLATES = (Path(__file__).resolve().parent.parent / "plasticsense" / "templates" / "index.html").read_text(encoding="utf-8")


def test_confidence_badge_is_rendered_from_the_backend_threshold():
    assert 'id="conf-val-label"' in TEMPLATES
    assert 'class="badge-conf">0.60<' not in TEMPLATES
    assert "conf_threshold" in TEMPLATES


def test_frontend_refreshes_confidence_badge_from_live_payload():
    assert "elConfThresholdLabel" in APP_JS
    assert "decision.confidence_threshold.toFixed(2)" in APP_JS
