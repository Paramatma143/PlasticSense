"""Machine QR flow tests.

The laptop dashboard QR must encode a URL a phone on the same LAN can open.
The backend rewrites loopback dashboard hosts to the laptop's LAN address in
``claim_url``; the dashboard JS must use that URL (not ``window.location.origin``,
which is ``localhost``/``127.0.0.1`` when the operator opens the dashboard
locally) or the phone lands on its own loopback and the portal never loads.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pytest
from fastapi import FastAPI
from fastapi.templating import Jinja2Templates
from fastapi.testclient import TestClient

import plasticsense.portal.routes as portal_routes
from plasticsense.config import TEMPLATES_DIR
from plasticsense.portal.routes import create_portal_router
from plasticsense.services.customer_rewards import CustomerRewardsService

_ROOT = Path(__file__).resolve().parent.parent
PORTAL_ADMIN_JS = (
    _ROOT / "plasticsense" / "static" / "js" / "portal-admin.js"
).read_text(encoding="utf-8")


@pytest.fixture()
def portal(tmp_path: Path) -> CustomerRewardsService:
    return CustomerRewardsService(db_path=tmp_path / "qr.db")


@pytest.fixture()
def client(portal: CustomerRewardsService) -> TestClient:
    app = FastAPI()
    app.include_router(
        create_portal_router(portal, Jinja2Templates(directory=str(TEMPLATES_DIR)))
    )
    with TestClient(app) as test_client:
        yield test_client


def _create_session(client: TestClient, host: str = "localhost:8000"):
    response = client.post("/api/machine/session", headers={"host": host})
    assert response.status_code == 200, response.text
    return response.json()


# ---------------------------------------------------------------------------
# QR payload URL contract
# ---------------------------------------------------------------------------
def test_machine_session_returns_phone_reachable_claim_url(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(portal_routes, "detect_lan_ip", lambda: "192.168.1.50")
    session = _create_session(client, host="localhost:8000")

    parsed = urlparse(session["claim_url"])
    assert parsed.scheme == "http"
    assert parsed.netloc == "192.168.1.50:8000"
    assert parsed.path == "/portal/scan"
    assert parse_qs(parsed.query)["code"] == [session["code"]]
    assert session["claim_path"] == f"/portal/scan?code={session['code']}"


def test_machine_session_rewrites_loopback_host_header(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Dashboard opened via 127.0.0.1 must still produce a LAN QR URL."""
    monkeypatch.setattr(portal_routes, "detect_lan_ip", lambda: "10.0.0.7")
    session = _create_session(client, host="127.0.0.1:8000")
    assert urlparse(session["claim_url"]).netloc == "10.0.0.7:8000"


def test_machine_session_keeps_lan_host_header(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """A dashboard already opened via the LAN IP keeps that address."""
    monkeypatch.setattr(portal_routes, "detect_lan_ip", lambda: "10.0.0.7")
    session = _create_session(client, host="192.168.1.20:8000")
    assert urlparse(session["claim_url"]).netloc == "192.168.1.20:8000"


def test_dashboard_js_encodes_server_claim_url_not_origin():
    """Regression guard: the QR must prefer session.claim_url from the API.

    ``window.location.origin`` is only a fallback for older servers; when the
    dashboard is opened via localhost it would bake a loopback URL into the QR
    that no phone can reach.
    """
    assert "session.claim_url ||" in PORTAL_ADMIN_JS


# ---------------------------------------------------------------------------
# End-to-end: scan URL -> login -> claim -> deposit attribution
# ---------------------------------------------------------------------------
def test_scanned_qr_url_connects_to_active_machine_session(
    client: TestClient, portal: CustomerRewardsService
):
    session = _create_session(client)
    code = session["code"]

    # The scan page is served and bounces signed-out users to login.
    scan = client.get(f"/portal/scan?code={code}", follow_redirects=False)
    assert scan.status_code == 303
    assert "/portal/login" in scan.headers["location"]

    register = client.post(
        "/portal/api/register",
        json={"phone": "9812345678", "name": "QR User", "password": "secret123"},
    )
    assert register.status_code == 201, register.text

    # Follow the QR link: the code rides through the login redirect.
    login_next = unquote(scan.headers["location"].split("next=", 1)[1])
    assert f"code={code}" in login_next

    info = client.get(f"/portal/api/machine-session/{code}")
    assert info.status_code == 200
    assert info.json()["session"]["status"] == "active"

    claim = client.post(f"/portal/api/machine-session/{code}/claim")
    assert claim.status_code == 200
    assert claim.json()["session"]["claimed_by_me"] is True

    customer = portal.authenticate("9812345678", "secret123")
    credited = portal.credit_deposit("TXN-QR-1", "PS-01", "PET", 30.0, 1.25)
    assert credited is not None
    assert credited["customer_id"] == customer["customer_id"]
    assert portal.get_machine_session(code)["status"] == "completed"
