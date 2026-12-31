"""Frontend weight-display contract checks.

The UI must render: real fresh measurements as `Weight: X.X g`, no reading as
`Sensor unavailable`, and mock values only as `Demo weight` — never as live
data. Hardcoded demo-weight text must be gone from the live page.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
APP_JS = (_ROOT / "plasticsense" / "static" / "js" / "app.js").read_text(encoding="utf-8")
INDEX_HTML = (_ROOT / "plasticsense" / "templates" / "index.html").read_text(encoding="utf-8")


def test_index_has_live_weight_element_with_unavailable_default():
    assert 'id="live-weight-val"' in INDEX_HTML
    assert "Sensor unavailable</span>" in INDEX_HTML


def test_index_no_hardcoded_mock_weight_text():
    assert "Mock Weight Provider Active" not in INDEX_HTML


def test_app_js_renders_all_three_weight_states():
    # Real measurement: `Weight: 12.4 g`
    assert "Weight: ${" in APP_JS and "toFixed(1)} g" in APP_JS
    # Unavailable:
    assert "Sensor unavailable" in APP_JS
    # Explicit demo label:
    assert "'Demo weight'" in APP_JS


def test_app_js_reads_live_weight_from_detection_payload():
    # The live weight is read from the live-detection payload; the staged
    # (IR) reading is the fallback when the live telemetry is unavailable.
    assert "renderLiveWeight(decision && decision.weight, decision && decision.pending)" in APP_JS
    assert "pending.weight_grams" in APP_JS
    assert "(staged)" in APP_JS


def test_app_js_labels_mock_result_weights_as_demo():
    assert "result.is_mock_weight" in APP_JS
    assert "(demo)" in APP_JS


def test_app_js_never_renders_mock_or_missing_as_live_value():
    # The mock branch is checked before the numeric branch.
    mock_idx = APP_JS.index("weight.is_mock")
    value_idx = APP_JS.index("weight.weight_grams")
    assert mock_idx < value_idx, "demo check must come before value rendering"
