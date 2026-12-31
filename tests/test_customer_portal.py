"""
Customer Rewards Portal tests.

Covers account isolation, hashed passwords, session validation, QR claim
rules, deposit crediting (including duplicate callbacks and stale sessions),
and atomic/idempotent prototype voucher redemption.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.templating import Jinja2Templates
from fastapi.testclient import TestClient

from plasticsense.config import DEMO_CUSTOMER_PASSWORD, DEMO_CUSTOMER_PHONE, TEMPLATES_DIR
from plasticsense.portal.routes import create_portal_router
from plasticsense.services.customer_rewards import (
    CustomerRewardsService,
    InsufficientPointsError,
)


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "portal.db"


@pytest.fixture()
def portal(db_path: Path) -> CustomerRewardsService:
    return CustomerRewardsService(db_path=db_path)


def _app(portal: CustomerRewardsService) -> FastAPI:
    app = FastAPI()
    app.include_router(
        create_portal_router(
            portal, Jinja2Templates(directory=str(TEMPLATES_DIR))
        )
    )
    return app


@pytest.fixture()
def client(portal: CustomerRewardsService) -> TestClient:
    with TestClient(_app(portal)) as test_client:
        yield test_client


def _register(portal, phone="9876543210", name="Asha", password="secret123"):
    return portal.register_customer(phone, name, password)


def _login(client: TestClient, phone: str, password: str) -> None:
    response = client.post(
        "/portal/api/login", json={"phone": phone, "password": password}
    )
    assert response.status_code == 200, response.text


# ---------------------------------------------------------------------------
# Accounts, passwords and sessions
# ---------------------------------------------------------------------------
def test_password_is_hashed_and_never_stored_plaintext(portal, db_path):
    customer = _register(portal)

    with sqlite3.connect(db_path) as conn:
        stored = conn.execute(
            "SELECT password_hash FROM customers WHERE customer_id = ?",
            (customer["customer_id"],),
        ).fetchone()[0]

    assert "secret123" not in stored
    assert stored.startswith("pbkdf2_sha256$")
    assert portal.authenticate("9876543210", "secret123") is not None
    assert portal.authenticate("9876543210", "wrong-password") is None


def test_duplicate_phone_is_rejected(portal):
    _register(portal)
    with pytest.raises(Exception) as exc:
        _register(portal, name="Someone else")
    assert getattr(exc.value, "status_code", None) == 409


def test_login_sets_httponly_cookie_and_me_requires_it(client, portal):
    _register(portal)
    assert client.get("/portal/api/me").status_code == 401

    _login(client, "9876543210", "secret123")
    cookie = client.cookies.get("ps_customer_session")
    assert cookie

    response = client.get("/portal/api/me")
    assert response.status_code == 200
    body = response.json()
    assert body["customer"]["name"] == "Asha"
    assert body["points"] == 0


def test_bad_password_and_logout(client, portal):
    _register(portal)
    bad = client.post(
        "/portal/api/login",
        json={"phone": "9876543210", "password": "nope"},
    )
    assert bad.status_code == 401

    _login(client, "9876543210", "secret123")
    assert client.post("/portal/api/logout").status_code == 200
    assert client.get("/portal/api/me").status_code == 401


def test_html_pages_redirect_when_signed_out(client):
    response = client.get("/portal/dashboard", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/portal/login")

    scan = client.get("/portal/scan?code=ABCD2345", follow_redirects=False)
    assert scan.status_code == 303
    assert "/portal/login" in scan.headers["location"]


# ---------------------------------------------------------------------------
# Machine QR session validation
# ---------------------------------------------------------------------------
def test_qr_claim_is_server_validated_and_single_customer(portal):
    asha = _register(portal)
    bala = _register(portal, phone="9123456780", name="Bala")
    session = portal.create_or_get_machine_session()
    code = session["code"]

    claimed = portal.claim_machine_session(code, asha["customer_id"])
    assert claimed["status"] == "claimed"
    assert claimed["customer_id"] == asha["customer_id"]

    # Repeated claim by the same customer is idempotent.
    again = portal.claim_machine_session(code, asha["customer_id"])
    assert again["status"] == "claimed"

    with pytest.raises(Exception) as exc:
        portal.claim_machine_session(code, bala["customer_id"])
    assert getattr(exc.value, "status_code", None) == 410


def test_unknown_and_expired_qr_are_rejected(portal, db_path):
    asha = _register(portal)
    with pytest.raises(Exception):
        portal.claim_machine_session("ZZZZ9999", asha["customer_id"])

    session = portal.create_or_get_machine_session()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE machine_sessions SET expires_at = ? WHERE code = ?",
            (1.0, session["code"]),
        )
        conn.commit()

    assert portal.get_machine_session(session["code"])["status"] == "expired"
    with pytest.raises(Exception) as exc:
        portal.claim_machine_session(session["code"], asha["customer_id"])
    assert getattr(exc.value, "status_code", None) == 410


def test_expired_claim_never_earns_points(portal, db_path):
    asha = _register(portal)
    session = portal.create_or_get_machine_session()
    portal.claim_machine_session(session["code"], asha["customer_id"])

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE machine_sessions SET expires_at = ? WHERE code = ?",
            (1.0, session["code"]),
        )
        conn.commit()

    assert portal.credit_deposit("TXN-OLD", "PS-01", "PET", 25.0, 1.25) is None
    assert portal.get_summary(asha["customer_id"])["points"] == 0


# ---------------------------------------------------------------------------
# Deposit crediting and account isolation
# ---------------------------------------------------------------------------
def test_successful_deposit_credits_only_the_linked_customer(portal):
    asha = _register(portal)
    bala = _register(portal, phone="9123456780", name="Bala")
    session = portal.create_or_get_machine_session()
    portal.claim_machine_session(session["code"], asha["customer_id"])

    credited = portal.credit_deposit("TXN-100", "PS-01", "PET", 30.0, 1.25)
    assert credited is not None
    assert credited["customer_id"] == asha["customer_id"]

    asha_summary = portal.get_summary(asha["customer_id"])
    bala_summary = portal.get_summary(bala["customer_id"])
    assert asha_summary["points"] > 0
    assert bala_summary["points"] == 0
    assert bala_summary["deposits"] == []
    assert portal.get_machine_session(session["code"])["status"] == "completed"


def test_deposit_without_a_claim_earns_no_customer_points(portal):
    asha = _register(portal)
    assert portal.credit_deposit("TXN-NOCLAIM", "PS-01", "PET", 30.0, 1.25) is None
    assert portal.get_summary(asha["customer_id"])["points"] == 0


def test_duplicate_deposit_callback_never_credits_twice(portal):
    asha = _register(portal)
    session = portal.create_or_get_machine_session()
    portal.claim_machine_session(session["code"], asha["customer_id"])

    first = portal.credit_deposit("TXN-DUP", "PS-01", "PET", 30.0, 1.25)
    second = portal.credit_deposit("TXN-DUP", "PS-01", "PET", 30.0, 1.25)

    assert first["already_credited"] is False
    assert second["already_credited"] is True
    summary = portal.get_summary(asha["customer_id"])
    assert summary["points"] == first["points_awarded"]
    assert len(summary["deposits"]) == 1


def test_rejected_or_zero_reward_deposit_earns_no_points(portal):
    asha = _register(portal)
    session = portal.create_or_get_machine_session()
    portal.claim_machine_session(session["code"], asha["customer_id"])

    assert portal.credit_deposit("TXN-ZERO", "PS-01", "PET", 30.0, 0.0) is None
    assert portal.get_summary(asha["customer_id"])["points"] == 0
    # The untouched claim can still be used by a real accepted deposit.
    assert portal.credit_deposit("TXN-REAL", "PS-01", "PET", 30.0, 1.25) is not None


# ---------------------------------------------------------------------------
# Redemption
# ---------------------------------------------------------------------------
def _fund(portal, customer_id, transactions=10):
    for index in range(transactions):
        session = portal.create_or_get_machine_session()
        portal.claim_machine_session(session["code"], customer_id)
        portal.credit_deposit(
            f"TXN-FUND-{index}", "PS-01", "PET", 30.0, 1.25
        )


def test_redemption_is_atomic_and_idempotent(portal):
    asha = _register(portal)
    _fund(portal, asha["customer_id"])
    before = portal.get_summary(asha["customer_id"])["points"]
    assert before >= 100

    first = portal.redeem(asha["customer_id"], "redeem-key-1")
    after = portal.get_summary(asha["customer_id"])["points"]
    assert first["value_rupees"] == 10.0
    assert first["already_redeemed"] is False
    assert after == pytest.approx(before - 100)

    duplicate = portal.redeem(asha["customer_id"], "redeem-key-1")
    assert duplicate["already_redeemed"] is True
    assert duplicate["redemption_id"] == first["redemption_id"]
    assert portal.get_summary(asha["customer_id"])["points"] == pytest.approx(after)
    assert len(portal.list_redemptions(asha["customer_id"])) == 1


def test_redemption_below_threshold_is_rejected(portal):
    asha = _register(portal)
    with pytest.raises(InsufficientPointsError):
        portal.redeem(asha["customer_id"], "too-early")


# ---------------------------------------------------------------------------
# HTTP API flow and demo seeding
# ---------------------------------------------------------------------------
def test_api_claim_then_redeem_with_duplicate_request(client, portal):
    _register(portal)
    _login(client, "9876543210", "secret123")

    session = portal.create_or_get_machine_session()
    info = client.get(f"/portal/api/machine-session/{session['code']}")
    assert info.status_code == 200
    assert info.json()["session"]["status"] == "active"

    claim = client.post(f"/portal/api/machine-session/{session['code']}/claim")
    assert claim.status_code == 200
    assert claim.json()["session"]["claimed_by_me"] is True

    assert client.post(
        "/portal/api/machine-session/ZZZZ9999/claim"
    ).status_code == 400

    customer_id = portal.authenticate("9876543210", "secret123")["customer_id"]
    _fund(portal, customer_id)

    first = client.post(
        "/portal/api/redeem", json={"idempotency_key": "api-key-1"}
    )
    assert first.status_code == 200
    voucher = first.json()["redemption"]
    assert voucher["value_rupees"] == 10.0

    duplicate = client.post(
        "/portal/api/redeem", json={"idempotency_key": "api-key-1"}
    )
    assert duplicate.status_code == 200
    assert duplicate.json()["redemption"]["redemption_id"] == voucher["redemption_id"]


def test_seed_demo_account_is_idempotent(portal):
    first = portal.seed_demo_customer()
    second = portal.seed_demo_customer()

    assert first["created"] is True
    assert second["created"] is False
    customer = portal.authenticate(DEMO_CUSTOMER_PHONE, DEMO_CUSTOMER_PASSWORD)
    assert customer is not None
    summary = portal.get_summary(customer["customer_id"])
    assert summary["points"] >= summary["redemption_threshold_points"]
    assert len(summary["deposits"]) == 12
    assert all(deposit["is_demo"] for deposit in summary["deposits"])


# ---------------------------------------------------------------------------
# App integration: the intake endpoint only credits eligible deposits
# ---------------------------------------------------------------------------
def test_intake_endpoint_credits_only_real_successful_deposits(db_path):
    from fastapi.testclient import TestClient as _TestClient
    from plasticsense.app import create_app
    from plasticsense.services.pipeline import ProcessingResult

    app = create_app(db_path=db_path)
    service = app.state.customer_rewards
    customer = service.register_customer("9988776655", "Integration", "secret123")

    def fake_result(**overrides):
        values = dict(
            success=True,
            status_message="Recorded",
            transaction_id="TXN-IT-1",
            polymer_code="PET",
            polymer_name="Polyethylene Terephthalate",
            polymer_color="#148CEB",
            confidence=0.9,
            confidence_formatted="90.0%",
            weight_grams=30.0,
            weight_kg=0.03,
            weight_formatted="30.0 g",
            is_mock_weight=False,
            category="Mechanical",
            bin_id="2",
            bin_label="Mechanical Recycling",
            process_description="Test",
            reward_amount=1.25,
            reward_formatted="₹1.25",
            reward_points=1.25,
            item_id=1,
            snapshot_base64=None,
            steps=[],
        )
        values.update(overrides)
        return ProcessingResult(**values)

    client = _TestClient(app)

    session = service.create_or_get_machine_session()
    service.claim_machine_session(session["code"], customer["customer_id"])
    app.state.pipeline_service.process_current_item = lambda **kwargs: fake_result()
    response = client.post("/api/intake/process", json={})
    assert response.status_code == 200
    assert response.json()["customer_reward"]["points_awarded"] > 0

    # A simulated (mock) weight must never earn customer points.
    session = service.create_or_get_machine_session()
    service.claim_machine_session(session["code"], customer["customer_id"])
    before = service.get_summary(customer["customer_id"])["points"]
    app.state.pipeline_service.process_current_item = lambda **kwargs: fake_result(
        transaction_id="TXN-IT-MOCK", is_mock_weight=True
    )
    response = client.post("/api/intake/process", json={})
    assert response.status_code == 200
    assert response.json()["customer_reward"] is None
    assert service.get_summary(customer["customer_id"])["points"] == before

    # A rejected item earns no customer points even though it is recorded.
    session = service.create_or_get_machine_session()
    service.claim_machine_session(session["code"], customer["customer_id"])
    app.state.pipeline_service.process_current_item = lambda **kwargs: fake_result(
        transaction_id="TXN-IT-REJECT", is_rejected=True, reward_amount=0.0
    )
    response = client.post("/api/intake/process", json={})
    assert response.status_code == 200
    assert response.json()["customer_reward"] is None
    assert service.get_summary(customer["customer_id"])["points"] == before
