"""
HTTP routes for the PlasticSense Customer Rewards Portal.

The portal is intentionally small: login/registration, a dashboard with the
customer's deposits and points, a QR machine-session claim page, and an
idempotent demo-voucher redemption endpoint.
"""

from __future__ import annotations

import logging
import socket
from typing import Any, Dict, Optional
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from plasticsense.config import (
    CUSTOMER_COOKIE_NAME,
    CUSTOMER_COOKIE_SECURE,
    CUSTOMER_SESSION_TTL_S,
    DEMO_CUSTOMER_PHONE,
    MACHINE_ID,
    REDEMPTION_THRESHOLD_POINTS,
    REDEMPTION_VALUE_RUPEES,
)
from plasticsense.services.customer_rewards import (
    CustomerRewardsService,
    PortalError,
)

logger = logging.getLogger("plasticsense.portal")


class LoginBody(BaseModel):
    phone: str
    password: str
    next: Optional[str] = None


class RegisterBody(BaseModel):
    phone: str
    name: str
    password: str
    next: Optional[str] = None


class RedeemBody(BaseModel):
    idempotency_key: Optional[str] = None
    upi_id: str


def detect_lan_ip() -> str:
    """Best-effort IPv4 address of this laptop on the local network."""
    # UDP connect() only performs a route lookup (no packets are sent), so any
    # reachable destination reveals the source address a phone can dial. Try
    # the common home-gateway guess first, then a public address for LANs that
    # do not use 192.168.1.x.
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for target in (("192.168.1.1", 80), ("8.8.8.8", 80)):
            try:
                sock.connect(target)
                ip = sock.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
            except OSError:
                continue
    finally:
        sock.close()
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def build_public_base(hostname: Optional[str], port: Optional[int], scheme: str = "http") -> str:
    """Use the request host, except loopback which a phone cannot open."""
    host = hostname or "127.0.0.1"
    if host in {"localhost", "127.0.0.1", "::1"}:
        host = detect_lan_ip()
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        return f"{scheme}://{host}:{port}"
    return f"{scheme}://{host}"


def _safe_next(raw: Optional[str], fallback: str = "/portal/dashboard") -> str:
    """Only allow same-site portal redirects (prevents open redirects)."""
    if raw and raw.startswith("/portal") and not raw.startswith("//"):
        return raw
    return fallback


def _sanitize_session(
    session: Optional[Dict[str, Any]], customer_id: str
) -> Optional[Dict[str, Any]]:
    if session is None:
        return None
    return {
        "code": session["code"],
        "machine_id": session["machine_id"],
        "status": session["status"],
        "expires_at": session["expires_at"],
        "expires_in_s": session["expires_in_s"],
        "claimed_by_me": session.get("customer_id") == customer_id,
    }


def create_portal_router(
    portal: CustomerRewardsService,
    templates: Jinja2Templates,
) -> APIRouter:
    router = APIRouter()

    def _current(request: Request) -> Optional[Dict[str, Any]]:
        return portal.get_customer_for_token(request.cookies.get(CUSTOMER_COOKIE_NAME))

    def _require(request: Request) -> Dict[str, Any]:
        customer = _current(request)
        if customer is None:
            raise HTTPException(status_code=401, detail="Please sign in first.")
        return customer

    def _portal_error(exc: PortalError) -> HTTPException:
        return HTTPException(status_code=exc.status_code, detail=exc.detail)

    def _set_cookie(response: JSONResponse, token: str, ttl_s: float) -> None:
        response.set_cookie(
            key=CUSTOMER_COOKIE_NAME,
            value=token,
            max_age=int(ttl_s),
            httponly=True,
            samesite="lax",
            secure=CUSTOMER_COOKIE_SECURE,
            path="/",
        )

    def _no_store(response: HTMLResponse | JSONResponse) -> Any:
        response.headers["Cache-Control"] = "no-store"
        return response

    # ------------------------------------------------------------------
    # HTML pages
    # ------------------------------------------------------------------
    @router.get("/portal", response_class=HTMLResponse)
    def portal_root(request: Request):
        if _current(request) is None:
            return RedirectResponse(url="/portal/login", status_code=303)
        return RedirectResponse(url="/portal/dashboard", status_code=303)

    @router.get("/portal/login", response_class=HTMLResponse)
    def login_page(request: Request, next: Optional[str] = None):
        if _current(request) is not None:
            return RedirectResponse(url="/portal/dashboard", status_code=303)
        return _no_store(
            templates.TemplateResponse(
                request=request,
                name="portal_login.html",
                context={
                    "next_path": _safe_next(next),
                    "redemption_threshold": REDEMPTION_THRESHOLD_POINTS,
                    "redemption_value": REDEMPTION_VALUE_RUPEES,
                    "demo_phone": DEMO_CUSTOMER_PHONE,
                },
            )
        )

    @router.get("/portal/register", response_class=HTMLResponse)
    def register_page(request: Request, next: Optional[str] = None):
        if _current(request) is not None:
            return RedirectResponse(url="/portal/dashboard", status_code=303)
        return _no_store(
            templates.TemplateResponse(
                request=request,
                name="portal_register.html",
                context={"next_path": _safe_next(next)},
            )
        )

    @router.get("/portal/dashboard", response_class=HTMLResponse)
    def dashboard_page(request: Request):
        customer = _current(request)
        if customer is None:
            return RedirectResponse(
                url=f"/portal/login?next={quote('/portal/dashboard')}",
                status_code=303,
            )
        return _no_store(
            templates.TemplateResponse(
                request=request,
                name="portal_dashboard.html",
                context={
                    "customer": customer,
                    "machine_id": MACHINE_ID,
                    "redemption_threshold": REDEMPTION_THRESHOLD_POINTS,
                    "redemption_value": REDEMPTION_VALUE_RUPEES,
                },
            )
        )

    @router.get("/portal/scan", response_class=HTMLResponse)
    def scan_page(request: Request, code: Optional[str] = None):
        customer = _current(request)
        target = f"/portal/scan?code={quote(code)}" if code else "/portal/scan"
        if customer is None:
            return RedirectResponse(
                url=f"/portal/login?next={quote(target)}", status_code=303
            )
        return _no_store(
            templates.TemplateResponse(
                request=request,
                name="portal_scan.html",
                context={
                    "customer": customer,
                    "code": (code or "").strip().upper(),
                    "machine_id": MACHINE_ID,
                },
            )
        )

    # ------------------------------------------------------------------
    # Authentication API
    # ------------------------------------------------------------------
    @router.post("/portal/api/login")
    def login(payload: LoginBody):
        customer = portal.authenticate(payload.phone, payload.password)
        if customer is None:
            raise HTTPException(
                status_code=401, detail="Invalid phone number or password."
            )
        session = portal.create_session(customer["customer_id"])
        response = JSONResponse(
            content={
                "customer": customer,
                "redirect": _safe_next(payload.next),
            }
        )
        _set_cookie(
            response,
            session["token"],
            session["ttl_s"] or CUSTOMER_SESSION_TTL_S,
        )
        return _no_store(response)

    @router.post("/portal/api/register")
    def register(payload: RegisterBody):
        try:
            customer = portal.register_customer(
                payload.phone, payload.name, payload.password
            )
        except PortalError as exc:
            raise _portal_error(exc) from exc
        session = portal.create_session(customer["customer_id"])
        response = JSONResponse(
            content={
                "customer": customer,
                "redirect": _safe_next(payload.next),
            },
            status_code=201,
        )
        _set_cookie(
            response,
            session["token"],
            session["ttl_s"] or CUSTOMER_SESSION_TTL_S,
        )
        return _no_store(response)

    @router.post("/portal/api/logout")
    def logout(request: Request):
        portal.delete_session(request.cookies.get(CUSTOMER_COOKIE_NAME))
        response = JSONResponse(content={"status": "logged_out"})
        response.delete_cookie(CUSTOMER_COOKIE_NAME, path="/")
        return response

    # ------------------------------------------------------------------
    # Customer API
    # ------------------------------------------------------------------
    @router.get("/portal/api/me")
    def me(request: Request):
        customer = _require(request)
        try:
            summary = portal.get_summary(customer["customer_id"])
        except PortalError as exc:
            raise _portal_error(exc) from exc
        return _no_store(JSONResponse(content=summary))

    @router.get("/portal/api/machine-session/{code}")
    def machine_session(code: str, request: Request):
        customer = _require(request)
        session = portal.get_machine_session(code)
        if session is None:
            raise HTTPException(status_code=404, detail="That QR code is not recognised.")
        if session["status"] == "expired":
            raise HTTPException(
                status_code=410,
                detail="This QR code has expired. Ask the operator for a new one.",
            )
        if (
            session["status"] == "claimed"
            and session.get("customer_id") != customer["customer_id"]
        ):
            raise HTTPException(
                status_code=409,
                detail="This machine session is already linked to another customer.",
            )
        if session["status"] == "completed":
            raise HTTPException(
                status_code=410,
                detail="This machine session has already been used.",
            )
        return _no_store(
            JSONResponse(
                content={"session": _sanitize_session(session, customer["customer_id"])}
            )
        )

    @router.post("/portal/api/machine-session/{code}/claim")
    def claim_machine_session(code: str, request: Request):
        customer = _require(request)
        try:
            session = portal.claim_machine_session(
                code, customer["customer_id"]
            )
        except PortalError as exc:
            raise _portal_error(exc) from exc
        summary = portal.get_summary(customer["customer_id"])
        return _no_store(
            JSONResponse(
                content={
                    "session": _sanitize_session(session, customer["customer_id"]),
                    "customer": summary["customer"],
                }
            )
        )

    @router.post("/portal/api/redeem")
    def redeem(payload: RedeemBody, request: Request):
        customer = _require(request)
        try:
            redemption = portal.redeem(
                customer["customer_id"], payload.idempotency_key, payload.upi_id
            )
        except PortalError as exc:
            raise _portal_error(exc) from exc
        summary = portal.get_summary(customer["customer_id"])
        return _no_store(
            JSONResponse(
                content={
                    "redemption": redemption,
                    "points": summary["points"],
                    "rupee_value": summary["rupee_value"],
                    "can_redeem": summary["can_redeem"],
                    "bank_settlement": False,
                }
            )
        )

    @router.post("/portal/api/redemptions/{redemption_id}/opened")
    def redemption_opened(redemption_id: str, request: Request):
        customer = _require(request)
        try:
            redemption = portal.mark_redemption_opened(
                customer["customer_id"], redemption_id
            )
        except PortalError as exc:
            raise _portal_error(exc) from exc
        return _no_store(JSONResponse(content={"redemption": redemption, "bank_settlement": False}))

    @router.post("/portal/api/redemptions/{redemption_id}/cancel")
    def redemption_cancel(redemption_id: str, request: Request):
        customer = _require(request)
        try:
            redemption = portal.cancel_redemption(
                redemption_id, customer_id=customer["customer_id"], reason="customer_cancelled"
            )
        except PortalError as exc:
            raise _portal_error(exc) from exc
        summary = portal.get_summary(customer["customer_id"])
        return _no_store(
            JSONResponse(
                content={
                    "redemption": redemption,
                    "points": summary["points"],
                    "rupee_value": summary["rupee_value"],
                }
            )
        )

    @router.get("/portal/api/info")
    def portal_info(request: Request):
        """Runtime LAN URL. Loopback hosts are rewritten to this laptop's LAN IP."""
        base = build_public_base(request.url.hostname, request.url.port, request.url.scheme)
        return {
            "machine_id": MACHINE_ID,
            "portal_url": f"{base}/portal",
            "scan_url": f"{base}/portal/scan",
        }

    # ------------------------------------------------------------------
    # Admin dashboard: machine QR session (displayed next to the machine)
    # ------------------------------------------------------------------
    @router.post("/api/machine/session")
    def create_machine_session(request: Request, new: bool = False):
        session = portal.create_or_get_machine_session(force_new=new)
        base = build_public_base(request.url.hostname, request.url.port, request.url.scheme)
        session["claim_path"] = f"/portal/scan?code={quote(session['code'])}"
        session["claim_url"] = f"{base}{session['claim_path']}"
        session["portal_url"] = f"{base}/portal"
        return JSONResponse(content=session)

    @router.get("/api/incentive/summary")
    def incentive_summary():
        return JSONResponse(content=portal.operator_summary())

    @router.post("/api/incentive/redemptions/{redemption_id}/confirm")
    def confirm_redemption(redemption_id: str):
        try:
            redemption = portal.mark_redemption_paid_by_operator(redemption_id)
        except PortalError as exc:
            raise _portal_error(exc) from exc
        return JSONResponse(
            content={
                "redemption": redemption,
                "bank_settlement": False,
                "note": "Operator confirmed this prototype request. No bank settlement was verified.",
            }
        )

    @router.post("/api/incentive/redemptions/{redemption_id}/fail")
    def fail_redemption(redemption_id: str):
        try:
            redemption = portal.cancel_redemption(
                redemption_id, reason="operator_marked_failed"
            )
        except PortalError as exc:
            raise _portal_error(exc) from exc
        return JSONResponse(content={"redemption": redemption, "bank_settlement": False})

    @router.get("/api/machine/session/{code}")
    def machine_session_status(code: str):
        session = portal.get_machine_session(code)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown machine session.")
        return JSONResponse(content=session)

    return router
