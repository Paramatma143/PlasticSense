"""
Customer Rewards Portal persistence and business rules.

This module owns the customer accounts, login sessions, machine QR sessions,
deposit attribution, points and demo vouchers. It deliberately lives beside
the existing machine ledger (same SQLite file) and never modifies the YOLO,
weighing, routing or ESP32 code paths.

Prototype rules
---------------
* Customer points are separate from the machine's 1-point-per-rupee ledger.
* Recovered rate card: 10 customer points = ₹1; 100 points = ₹10.
* Only a successfully routed, non-rejected, real-sensor deposit linked to a
  live QR session earns points. Simulated weights are never credited.
* A QR only identifies a machine session. It never contains a customer id,
  points or a reward amount.
* UPI redemption reserves points and opens a payment request. Opening the
  link is not a bank settlement.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import logging
import re
import secrets
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from plasticsense.config import (
    CUSTOMER_POINTS_PER_RUPEE,
    CUSTOMER_PROTOTYPE_RATES,
    CUSTOMER_SESSION_TTL_S,
    DB_PATH,
    DEMO_CUSTOMER_NAME,
    DEMO_CUSTOMER_PASSWORD,
    DEMO_CUSTOMER_PHONE,
    MACHINE_CLAIM_TTL_S,
    MACHINE_ID,
    MACHINE_QR_TTL_S,
    POLYMER_MARKET_RATES,
    REDEMPTION_THRESHOLD_POINTS,
    REDEMPTION_VALUE_RUPEES,
)

logger = logging.getLogger("plasticsense.customer_rewards")

PBKDF2_ITERATIONS = 200_000
PHONE_RE = re.compile(r"\D+")


class PortalError(Exception):
    """Base error carrying an HTTP status suitable for the portal API."""

    status_code = 400

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class DuplicateCustomerError(PortalError):
    status_code = 409


class InvalidCredentialsError(PortalError):
    status_code = 401


class SessionUnavailableError(PortalError):
    status_code = 410


class InsufficientPointsError(PortalError):
    status_code = 400


def _now() -> float:
    return time.time()


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    """PBKDF2-HMAC-SHA256 with a random per-user salt. Never stores plaintext."""
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt, expected = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), expected)
    except (ValueError, TypeError):
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def normalize_phone(phone: str) -> str:
    digits = PHONE_RE.sub("", phone or "")
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    if not (10 <= len(digits) <= 15):
        raise PortalError("Enter a valid phone number (10-15 digits).")
    return digits


UPI_VPA_RE = re.compile(r"^[a-zA-Z0-9.\-_]{2,256}@[a-zA-Z][a-zA-Z0-9.\-]{1,63}$")
REDEMPTION_OPEN_STATUSES = ("pending", "processing")


def explain_customer_points(
    polymer_code: str,
    weight_grams: float,
    reward_amount: float = 0.0,
) -> Dict[str, Any]:
    """Points from the central prototype rate card in ``config.py``.

    Rates were recovered from the existing customer portal configuration.
    They are ``POLYMER_MARKET_RATES`` converted at 10 customer points per ₹1
    (base_points = base_reward × 10, points_per_kg = rate_per_kg × 10).
    """
    code = (polymer_code or "").upper().strip()
    weight_kg = max(0.0, float(weight_grams or 0.0) / 1000.0)
    rate = CUSTOMER_PROTOTYPE_RATES.get(code)
    if rate is not None:
        base_points = float(rate["base_points"])
        points_per_kg = float(rate["points_per_kg"])
        points = base_points + weight_kg * points_per_kg
        rate_note = f"{base_points:g} pts + {points_per_kg:g} pts/kg"
        source = "category_rate_card"
    else:
        base_points = 0.0
        points_per_kg = 0.0
        points = max(0.0, float(reward_amount or 0.0)) * CUSTOMER_POINTS_PER_RUPEE
        rate_note = f"{CUSTOMER_POINTS_PER_RUPEE:g} pts per ₹1 of verified reward"
        source = "rupee_fallback"
    points = round(max(0.0, points), 2)
    return {
        "polymer_code": code,
        "weight_grams": round(max(0.0, float(weight_grams or 0.0)), 1),
        "base_points": base_points,
        "points_per_kg": points_per_kg,
        "points": points,
        "rate_note": rate_note,
        "rate_source": source,
        "rupee_value": round(points / CUSTOMER_POINTS_PER_RUPEE, 2),
    }


def calculate_customer_points(
    polymer_code: str,
    weight_grams: float,
    reward_amount: float = 0.0,
) -> float:
    """Prototype rate card; documented fallback is 10 points per ₹1."""
    return float(explain_customer_points(polymer_code, weight_grams, reward_amount)["points"])


def normalize_upi_id(upi_id: str) -> str:
    vpa = (upi_id or "").strip().lower()
    if not UPI_VPA_RE.match(vpa):
        raise PortalError("Enter a valid UPI ID such as name@okaxis.")
    return vpa


def build_upi_intent(
    upi_id: str,
    payee_name: str,
    amount_rupees: float,
    redemption_id: str,
) -> str:
    """UPI deep link that pays ``upi_id``. Opening it does not settle funds."""
    from urllib.parse import quote

    note = f"PlasticSense {redemption_id}"
    name = (payee_name or "PlasticSense Customer").strip()[:40]
    return (
        "upi://pay"
        f"?pa={quote(upi_id)}"
        f"&pn={quote(name)}"
        f"&am={amount_rupees:.2f}"
        f"&cu=INR"
        f"&tn={quote(note)}"
    )


def intake_reward_block_reason(result: Dict[str, Any]) -> Optional[str]:
    """Why an intake result must not earn customer points.

    Returns None only when the existing pipeline already accepted the item:
    supported category, real weight, customer-confirmed success, and routing
    that produced a positive reward. This function does not weigh or detect.
    """
    if not result.get("success"):
        message = str(result.get("error") or result.get("status_message") or "").lower()
        if "rout" in message:
            return "routing_failed"
        return "deposit_not_successful"
    if result.get("is_rejected") or str(result.get("category") or "").lower() == "rejected":
        return "rejected"
    detection_state = str(result.get("detection_state") or "").strip().upper()
    if detection_state and detection_state != "VALID":
        return "uncertain_detection"
    if result.get("is_mock_weight"):
        return "mock_weight"
    weight = result.get("weight_grams")
    if weight is None:
        return "missing_weight"
    try:
        if float(weight) <= 0:
            return "missing_weight"
    except (TypeError, ValueError):
        return "missing_weight"
    if float(result.get("reward_amount") or 0.0) <= 0:
        return "no_reward"
    code = str(result.get("polymer_code") or "").upper().strip()
    if code not in CUSTOMER_PROTOTYPE_RATES:
        return "unsupported_waste"
    if not result.get("transaction_id"):
        return "missing_transaction"
    return None


class CustomerRewardsService:
    """SQLite-backed customer portal service (thread-safe)."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    # ------------------------------------------------------------------
    # Storage helpers
    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Additive-only schema. Safe on an existing machine ledger."""
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id TEXT NOT NULL UNIQUE,
                    phone TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    points REAL NOT NULL DEFAULT 0,
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS customer_sessions (
                    token_hash TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS machine_sessions (
                    code TEXT PRIMARY KEY,
                    machine_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    customer_id TEXT,
                    claimed_at REAL,
                    completed_at REAL,
                    transaction_id TEXT
                );

                CREATE TABLE IF NOT EXISTS customer_deposits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id TEXT NOT NULL,
                    transaction_id TEXT NOT NULL UNIQUE,
                    machine_id TEXT NOT NULL,
                    polymer_code TEXT NOT NULL,
                    weight_grams REAL NOT NULL,
                    reward_amount REAL NOT NULL,
                    points_awarded REAL NOT NULL,
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS redemptions (
                    redemption_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    points_spent REAL NOT NULL,
                    value_rupees REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'issued',
                    created_at REAL NOT NULL,
                    UNIQUE (customer_id, idempotency_key)
                );

                CREATE INDEX IF NOT EXISTS idx_customer_sessions_customer
                    ON customer_sessions(customer_id);
                CREATE INDEX IF NOT EXISTS idx_machine_sessions_machine
                    ON machine_sessions(machine_id, status);
                CREATE INDEX IF NOT EXISTS idx_customer_deposits_customer
                    ON customer_deposits(customer_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_redemptions_customer
                    ON redemptions(customer_id, created_at);

                CREATE TABLE IF NOT EXISTS wallet_ledger (
                    ledger_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    entry_type TEXT NOT NULL,
                    points REAL NOT NULL,
                    balance_after REAL NOT NULL,
                    reference_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE (reference_id, entry_type)
                );

                CREATE INDEX IF NOT EXISTS idx_wallet_ledger_customer
                    ON wallet_ledger(customer_id, created_at);
                """
            )
            self._migrate_schema(conn)
            conn.commit()

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        """Additive columns only. Existing rows and tables stay in place."""
        additions = {
            "customer_deposits": {
                "previous_balance": "REAL",
                "balance_after": "REAL",
                "rate_note": "TEXT",
            },
            "redemptions": {
                "upi_vpa": "TEXT",
                "upi_uri": "TEXT",
                "updated_at": "REAL",
                "failure_reason": "TEXT",
                "confirmation_source": "TEXT",
                "bank_settled": "INTEGER NOT NULL DEFAULT 0",
            },
        }
        for table, columns in additions.items():
            existing = {
                row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for name, declaration in columns.items():
                if name not in existing:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {name} {declaration}"
                    )

    @staticmethod
    def _public_customer(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "customer_id": row["customer_id"],
            "phone": row["phone"],
            "name": row["name"],
            "points": round(float(row["points"]), 2),
            "is_demo": bool(row["is_demo"]),
            "created_at": row["created_at"],
        }

    def _expire_sessions(self, conn: sqlite3.Connection, now: float) -> None:
        conn.execute(
            "UPDATE machine_sessions SET status = 'expired' "
            "WHERE status IN ('active', 'claimed') AND expires_at <= ?",
            (now,),
        )
        conn.execute("DELETE FROM customer_sessions WHERE expires_at <= ?", (now,))

    # ------------------------------------------------------------------
    # Accounts, passwords and login sessions
    # ------------------------------------------------------------------
    def register_customer(
        self,
        phone: str,
        name: str,
        password: str,
        is_demo: bool = False,
    ) -> Dict[str, Any]:
        normalized_phone = normalize_phone(phone)
        clean_name = (name or "").strip()
        if not clean_name or len(clean_name) > 60:
            raise PortalError("Enter your name (1-60 characters).")
        if not isinstance(password, str) or not (6 <= len(password) <= 128):
            raise PortalError("Password must be 6-128 characters long.")

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT customer_id FROM customers WHERE phone = ?",
                (normalized_phone,),
            ).fetchone()
            if existing:
                raise DuplicateCustomerError(
                    "An account already exists for this phone number."
                )

            customer_id = f"CUST-{uuid.uuid4().hex[:8].upper()}"
            conn.execute(
                """
                INSERT INTO customers
                    (customer_id, phone, name, password_hash, points, is_demo, created_at)
                VALUES (?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    customer_id,
                    normalized_phone,
                    clean_name,
                    _hash_password(password),
                    1 if is_demo else 0,
                    _now(),
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
            ).fetchone()
        logger.info("Registered customer %s (%s).", customer_id, normalized_phone)
        return self._public_customer(row)

    def authenticate(self, phone: str, password: str) -> Optional[Dict[str, Any]]:
        try:
            normalized_phone = normalize_phone(phone)
        except PortalError:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE phone = ?", (normalized_phone,)
            ).fetchone()
        if row is None or not _verify_password(password or "", row["password_hash"]):
            return None
        return self._public_customer(row)

    def create_session(
        self, customer_id: str, ttl_s: int = CUSTOMER_SESSION_TTL_S
    ) -> Dict[str, Any]:
        token = secrets.token_urlsafe(32)
        now = _now()
        expires_at = now + max(60, int(ttl_s))
        with self._lock, self._connect() as conn:
            self._expire_sessions(conn, now)
            # Keep only a handful of live sessions per customer.
            conn.execute(
                """
                DELETE FROM customer_sessions
                WHERE customer_id = ? AND token_hash NOT IN (
                    SELECT token_hash FROM customer_sessions
                    WHERE customer_id = ?
                    ORDER BY created_at DESC LIMIT 4
                )
                """,
                (customer_id, customer_id),
            )
            conn.execute(
                "INSERT INTO customer_sessions (token_hash, customer_id, created_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (_hash_token(token), customer_id, now, expires_at),
            )
            conn.commit()
        return {"token": token, "expires_at": expires_at, "ttl_s": expires_at - now}

    def get_customer_for_token(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        now = _now()
        with self._lock, self._connect() as conn:
            self._expire_sessions(conn, now)
            conn.commit()
            row = conn.execute(
                """
                SELECT c.* FROM customer_sessions s
                JOIN customers c ON c.customer_id = s.customer_id
                WHERE s.token_hash = ? AND s.expires_at > ?
                """,
                (_hash_token(token), now),
            ).fetchone()
        return self._public_customer(row) if row else None

    def delete_session(self, token: Optional[str]) -> None:
        if not token:
            return
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM customer_sessions WHERE token_hash = ?",
                (_hash_token(token),),
            )
            conn.commit()

    def get_customer(self, customer_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
            ).fetchone()
        return self._public_customer(row) if row else None

    # ------------------------------------------------------------------
    # Machine QR sessions
    # ------------------------------------------------------------------
    @staticmethod
    def _new_code() -> str:
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        return "".join(secrets.choice(alphabet) for _ in range(8))

    def _session_dict(self, row: sqlite3.Row, now: Optional[float] = None) -> Dict[str, Any]:
        now = _now() if now is None else now
        status = row["status"]
        if status in ("active", "claimed") and float(row["expires_at"]) <= now:
            status = "expired"
        return {
            "code": row["code"],
            "machine_id": row["machine_id"],
            "status": status,
            "created_at": row["created_at"],
            "expires_at": row["expires_at"],
            "expires_in_s": max(0, int(float(row["expires_at"]) - now)),
            "customer_id": row["customer_id"],
            "customer_name": row["customer_name"] if "customer_name" in row.keys() else None,
            "claimed_at": row["claimed_at"],
            "completed_at": row["completed_at"],
            "transaction_id": row["transaction_id"],
        }

    def create_or_get_machine_session(
        self, machine_id: str = MACHINE_ID, force_new: bool = False
    ) -> Dict[str, Any]:
        now = _now()
        with self._lock, self._connect() as conn:
            self._expire_sessions(conn, now)
            if force_new:
                # Only rotate unused QR codes; a customer's live claim must not
                # be invalidated by the operator showing a fresh QR.
                conn.execute(
                    "UPDATE machine_sessions SET status = 'expired' "
                    "WHERE machine_id = ? AND status = 'active'",
                    (machine_id,),
                )
            statuses = "('active')" if force_new else "('active', 'claimed')"
            row = conn.execute(
                f"""
                SELECT ms.*, c.name AS customer_name
                FROM machine_sessions ms
                LEFT JOIN customers c ON c.customer_id = ms.customer_id
                WHERE ms.machine_id = ? AND ms.status IN {statuses}
                  AND ms.expires_at > ?
                ORDER BY ms.created_at DESC LIMIT 1
                """,
                (machine_id, now),
            ).fetchone()
            if row is None:
                code = self._new_code()
                expires_at = now + max(30, MACHINE_QR_TTL_S)
                conn.execute(
                    "INSERT INTO machine_sessions "
                    "(code, machine_id, created_at, expires_at, status) "
                    "VALUES (?, ?, ?, ?, 'active')",
                    (code, machine_id, now, expires_at),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT ms.*, NULL AS customer_name FROM machine_sessions ms "
                    "WHERE ms.code = ?",
                    (code,),
                ).fetchone()
            else:
                conn.commit()
        return self._session_dict(row, now)

    def get_machine_session(self, code: str) -> Optional[Dict[str, Any]]:
        now = _now()
        with self._lock, self._connect() as conn:
            self._expire_sessions(conn, now)
            conn.commit()
            row = conn.execute(
                """
                SELECT ms.*, c.name AS customer_name
                FROM machine_sessions ms
                LEFT JOIN customers c ON c.customer_id = ms.customer_id
                WHERE ms.code = ?
                """,
                ((code or "").strip().upper(),),
            ).fetchone()
        return self._session_dict(row, now) if row else None

    def claim_machine_session(self, code: str, customer_id: str) -> Dict[str, Any]:
        """Bind an authenticated customer to the next eligible deposit.

        Idempotent for the same customer; a session can never be claimed by a
        second account. Claiming extends the window so a scan is not wasted.
        """
        now = _now()
        normalized_code = (code or "").strip().upper()
        with self._lock, self._connect() as conn:
            self._expire_sessions(conn, now)
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM machine_sessions WHERE code = ?",
                    (normalized_code,),
                ).fetchone()
                if row is None:
                    raise PortalError("That QR code is not recognised.")
                if row["status"] == "claimed":
                    if row["customer_id"] != customer_id:
                        raise SessionUnavailableError(
                            "This machine session is already linked to another customer."
                        )
                    conn.commit()
                else:
                    if row["status"] != "active" or float(row["expires_at"]) <= now:
                        raise SessionUnavailableError(
                            "This QR code has expired. Ask the operator for a new one."
                        )

                    # A customer can only have one live claim per machine; a
                    # newer scan supersedes an older waiting claim.
                    conn.execute(
                        "UPDATE machine_sessions SET status = 'superseded' "
                        "WHERE machine_id = ? AND customer_id = ? AND status = 'claimed' "
                        "AND code <> ?",
                        (row["machine_id"], customer_id, normalized_code),
                    )
                    expires_at = now + max(30, MACHINE_CLAIM_TTL_S)
                    conn.execute(
                        "UPDATE machine_sessions SET status = 'claimed', customer_id = ?, "
                        "claimed_at = ?, expires_at = ? WHERE code = ?",
                        (customer_id, now, expires_at, normalized_code),
                    )
                    conn.commit()
            except Exception:
                conn.rollback()
                raise
        return self.get_machine_session(normalized_code) or {}

    def get_active_claim_for_customer(self, customer_id: str) -> Optional[Dict[str, Any]]:
        now = _now()
        with self._lock, self._connect() as conn:
            self._expire_sessions(conn, now)
            conn.commit()
            row = conn.execute(
                """
                SELECT ms.*, c.name AS customer_name
                FROM machine_sessions ms
                LEFT JOIN customers c ON c.customer_id = ms.customer_id
                WHERE ms.customer_id = ? AND ms.status = 'claimed' AND ms.expires_at > ?
                ORDER BY ms.claimed_at DESC LIMIT 1
                """,
                (customer_id, now),
            ).fetchone()
        return self._session_dict(row, now) if row else None

    # ------------------------------------------------------------------
    # Deposit attribution and points
    # ------------------------------------------------------------------
    def credit_deposit(
        self,
        transaction_id: str,
        machine_id: str,
        polymer_code: str,
        weight_grams: float,
        reward_amount: float,
        is_demo: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Credit the customer who claimed this machine's next deposit.

        Returns None when nobody is waiting or the deposit earns no points.
        Idempotent on ``transaction_id``: a repeated callback never credits
        twice.
        """
        if not transaction_id:
            return None
        # A zero reward means the machine rejected the item / issued no payout.
        if float(reward_amount or 0.0) <= 0.0:
            return None
        breakdown = explain_customer_points(polymer_code, weight_grams, reward_amount)
        points = float(breakdown["points"])
        if points <= 0:
            return None

        now = _now()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                """
                SELECT cd.*, c.name AS customer_name, c.points AS balance
                FROM customer_deposits cd
                JOIN customers c ON c.customer_id = cd.customer_id
                WHERE cd.transaction_id = ?
                """,
                (transaction_id,),
            ).fetchone()
            if existing:
                return {
                    "already_credited": True,
                    "customer_id": existing["customer_id"],
                    "customer_name": existing["customer_name"],
                    "polymer_code": existing["polymer_code"],
                    "weight_grams": round(float(existing["weight_grams"]), 1),
                    "points_awarded": round(float(existing["points_awarded"]), 2),
                    "rate_note": existing["rate_note"] if "rate_note" in existing.keys() else None,
                    "previous_balance": (
                        round(float(existing["previous_balance"]), 2)
                        if existing["previous_balance"] is not None
                        else None
                    ),
                    "balance": round(float(existing["balance"]), 2),
                    "transaction_id": existing["transaction_id"],
                }

            self._expire_sessions(conn, now)
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            try:
                session = conn.execute(
                    """
                    SELECT * FROM machine_sessions
                    WHERE machine_id = ? AND status = 'claimed' AND expires_at > ?
                    ORDER BY claimed_at ASC LIMIT 1
                    """,
                    (machine_id, now),
                ).fetchone()
                if session is None:
                    conn.commit()
                    return None

                customer = conn.execute(
                    "SELECT * FROM customers WHERE customer_id = ?",
                    (session["customer_id"],),
                ).fetchone()
                if customer is None:
                    conn.commit()
                    return None

                previous_balance = round(float(customer["points"]), 2)
                new_balance = round(previous_balance + points, 2)
                conn.execute(
                    """
                    INSERT INTO customer_deposits
                        (customer_id, transaction_id, machine_id, polymer_code,
                         weight_grams, reward_amount, points_awarded, is_demo, created_at,
                         previous_balance, balance_after, rate_note)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session["customer_id"],
                        transaction_id,
                        machine_id,
                        breakdown["polymer_code"],
                        breakdown["weight_grams"],
                        round(float(reward_amount), 2),
                        points,
                        1 if is_demo else 0,
                        now,
                        previous_balance,
                        new_balance,
                        breakdown["rate_note"],
                    ),
                )
                updated = conn.execute(
                    "UPDATE customers SET points = ? WHERE customer_id = ? AND points >= ?",
                    (new_balance, session["customer_id"], 0),
                )
                if updated.rowcount != 1:
                    raise PortalError("Wallet update was rejected.")
                self._insert_ledger(
                    conn,
                    customer_id=session["customer_id"],
                    entry_type="credit",
                    points=points,
                    balance_after=new_balance,
                    reference_id=transaction_id,
                    status="posted",
                    created_at=now,
                )
                conn.execute(
                    "UPDATE machine_sessions SET status = 'completed', "
                    "completed_at = ?, transaction_id = ? WHERE code = ?",
                    (now, transaction_id, session["code"]),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        logger.info(
            "Credited %.2f points to %s for %s (%s).",
            points,
            session["customer_id"],
            transaction_id,
            polymer_code,
        )
        return {
            "already_credited": False,
            "customer_id": session["customer_id"],
            "customer_name": customer["name"],
            "polymer_code": breakdown["polymer_code"],
            "weight_grams": breakdown["weight_grams"],
            "points_awarded": points,
            "rate_note": breakdown["rate_note"],
            "rate_source": breakdown["rate_source"],
            "rupee_value": breakdown["rupee_value"],
            "previous_balance": previous_balance,
            "balance": new_balance,
            "transaction_id": transaction_id,
        }

    def attribute_successful_intake(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Credit a QR-linked customer only when the intake result is eligible."""
        reason = intake_reward_block_reason(result)
        if reason:
            return {"credited": False, "reason": reason, "customer_reward": None}
        credited = self.credit_deposit(
            transaction_id=str(result.get("transaction_id")),
            machine_id=str(result.get("machine_id") or MACHINE_ID),
            polymer_code=str(result.get("polymer_code") or ""),
            weight_grams=float(result.get("weight_grams") or 0.0),
            reward_amount=float(result.get("reward_amount") or 0.0),
            is_demo=bool(result.get("is_demo")),
        )
        if credited is None:
            return {
                "credited": False,
                "reason": "no_active_customer_session",
                "customer_reward": None,
            }
        return {
            "credited": not credited.get("already_credited", False),
            "reason": "already_credited" if credited.get("already_credited") else None,
            "customer_reward": credited,
        }

    def _deposit_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "transaction_id": row["transaction_id"],
            "machine_id": row["machine_id"],
            "polymer_code": row["polymer_code"],
            "weight_grams": round(float(row["weight_grams"]), 1),
            "reward_amount": round(float(row["reward_amount"]), 2),
            "points_awarded": round(float(row["points_awarded"]), 2),
            "is_demo": bool(row["is_demo"]),
            "created_at": row["created_at"],
            "previous_balance": (
                round(float(row["previous_balance"]), 2)
                if "previous_balance" in row.keys() and row["previous_balance"] is not None
                else None
            ),
            "balance_after": (
                round(float(row["balance_after"]), 2)
                if "balance_after" in row.keys() and row["balance_after"] is not None
                else None
            ),
            "rate_note": row["rate_note"] if "rate_note" in row.keys() else None,
        }

    def list_deposits(self, customer_id: str, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM customer_deposits WHERE customer_id = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (customer_id, max(1, min(int(limit), 100))),
            ).fetchall()
        return [self._deposit_dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Redemption (prototype voucher)
    # ------------------------------------------------------------------
    def _redemption_dict(self, row: sqlite3.Row, already: bool = False) -> Dict[str, Any]:
        keys = row.keys()
        status = row["status"]
        return {
            "redemption_id": row["redemption_id"],
            "customer_id": row["customer_id"],
            "points_spent": round(float(row["points_spent"]), 2),
            "value_rupees": round(float(row["value_rupees"]), 2),
            "status": status,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"] if "updated_at" in keys else None,
            "upi_id": row["upi_vpa"] if "upi_vpa" in keys else None,
            "upi_uri": row["upi_uri"] if "upi_uri" in keys else None,
            "failure_reason": row["failure_reason"] if "failure_reason" in keys else None,
            "confirmation_source": (
                row["confirmation_source"] if "confirmation_source" in keys else None
            ),
            # Never report a bank settlement. This prototype has no payment gateway.
            "bank_settlement": False,
            "already_redeemed": already,
        }

    def _insert_ledger(
        self,
        conn: sqlite3.Connection,
        customer_id: str,
        entry_type: str,
        points: float,
        balance_after: float,
        reference_id: str,
        status: str,
        created_at: float,
    ) -> None:
        conn.execute(
            """
            INSERT INTO wallet_ledger
                (ledger_id, customer_id, entry_type, points, balance_after,
                 reference_id, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"LED-{uuid.uuid4().hex[:12].upper()}",
                customer_id,
                entry_type,
                round(float(points), 2),
                round(float(balance_after), 2),
                reference_id,
                status,
                created_at,
            ),
        )

    def list_redemptions(self, customer_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM redemptions WHERE customer_id = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (customer_id, max(1, min(int(limit), 50))),
            ).fetchall()
        return [self._redemption_dict(row) for row in rows]

    def redeem(
        self,
        customer_id: str,
        idempotency_key: Optional[str] = None,
        upi_id: str = "",
    ) -> Dict[str, Any]:
        """Reserve the redemption threshold and issue one UPI payment request.

        Points are reserved once. Repeating the same idempotency key returns
        the original request and does not reserve again. Status stays
        ``pending`` until a later explicit update. This does not contact a bank.
        """
        vpa = normalize_upi_id(upi_id)
        key = (idempotency_key or "").strip() or uuid.uuid4().hex
        if len(key) > 100:
            raise PortalError("Idempotency key is too long.")
        now = _now()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM redemptions WHERE customer_id = ? AND idempotency_key = ?",
                (customer_id, key),
            ).fetchone()
            if existing:
                return self._redemption_dict(existing, already=True)

            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM redemptions WHERE customer_id = ? AND idempotency_key = ?",
                    (customer_id, key),
                ).fetchone()
                if existing:
                    conn.commit()
                    return self._redemption_dict(existing, already=True)

                customer = conn.execute(
                    "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
                ).fetchone()
                if customer is None:
                    raise InvalidCredentialsError("Customer account not found.")
                balance = float(customer["points"])
                if balance + 1e-9 < REDEMPTION_THRESHOLD_POINTS:
                    raise InsufficientPointsError(
                        f"You need {REDEMPTION_THRESHOLD_POINTS:g} points to redeem "
                        f"(current balance: {balance:g})."
                    )

                redemption_id = f"RDM-{uuid.uuid4().hex[:10].upper()}"
                new_balance = round(balance - REDEMPTION_THRESHOLD_POINTS, 2)
                upi_uri = build_upi_intent(
                    vpa, customer["name"], REDEMPTION_VALUE_RUPEES, redemption_id
                )
                reserved = conn.execute(
                    """
                    UPDATE customers SET points = ?
                    WHERE customer_id = ? AND points + 1e-9 >= ?
                    """,
                    (new_balance, customer_id, REDEMPTION_THRESHOLD_POINTS),
                )
                if reserved.rowcount != 1:
                    raise InsufficientPointsError(
                        f"You need {REDEMPTION_THRESHOLD_POINTS:g} points to redeem."
                    )
                conn.execute(
                    """
                    INSERT INTO redemptions
                        (redemption_id, customer_id, idempotency_key, points_spent,
                         value_rupees, status, created_at, upi_vpa, upi_uri,
                         updated_at, bank_settled)
                    VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, 0)
                    """,
                    (
                        redemption_id,
                        customer_id,
                        key,
                        REDEMPTION_THRESHOLD_POINTS,
                        REDEMPTION_VALUE_RUPEES,
                        now,
                        vpa,
                        upi_uri,
                        now,
                    ),
                )
                self._insert_ledger(
                    conn,
                    customer_id=customer_id,
                    entry_type="reserve",
                    points=-REDEMPTION_THRESHOLD_POINTS,
                    balance_after=new_balance,
                    reference_id=redemption_id,
                    status="pending",
                    created_at=now,
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM redemptions WHERE redemption_id = ?",
                    (redemption_id,),
                ).fetchone()
            except sqlite3.IntegrityError:
                conn.rollback()
                raced = conn.execute(
                    "SELECT * FROM redemptions WHERE customer_id = ? AND idempotency_key = ?",
                    (customer_id, key),
                ).fetchone()
                if raced:
                    return self._redemption_dict(raced, already=True)
                raise
            except Exception:
                conn.rollback()
                raise
        logger.info(
            "Reserved %.2f points on %s for UPI request %s (not a bank settlement).",
            REDEMPTION_THRESHOLD_POINTS,
            customer_id,
            redemption_id,
        )
        return self._redemption_dict(row)

    def mark_redemption_opened(self, customer_id: str, redemption_id: str) -> Dict[str, Any]:
        """Customer opened the UPI link. This is not payment confirmation."""
        return self._transition_redemption(
            redemption_id,
            customer_id=customer_id,
            allowed_from=("pending",),
            new_status="processing",
            release_points=False,
        )

    def cancel_redemption(
        self,
        redemption_id: str,
        customer_id: Optional[str] = None,
        reason: str = "cancelled",
    ) -> Dict[str, Any]:
        """Release a reserved redemption. A second cancel does not refund twice."""
        return self._transition_redemption(
            redemption_id,
            customer_id=customer_id,
            allowed_from=REDEMPTION_OPEN_STATUSES,
            new_status="failed",
            release_points=True,
            failure_reason=reason,
        )

    def mark_redemption_paid_by_operator(self, redemption_id: str) -> Dict[str, Any]:
        """Operator confirms they sent the UPI payment.

        The stored status becomes ``paid`` with
        ``confirmation_source=operator_confirmed_prototype``. ``bank_settlement``
        stays false because this app has no payment-gateway callback.
        """
        return self._transition_redemption(
            redemption_id,
            customer_id=None,
            allowed_from=REDEMPTION_OPEN_STATUSES,
            new_status="paid",
            release_points=False,
            confirmation_source="operator_confirmed_prototype",
        )

    def _transition_redemption(
        self,
        redemption_id: str,
        customer_id: Optional[str],
        allowed_from: tuple,
        new_status: str,
        release_points: bool,
        failure_reason: Optional[str] = None,
        confirmation_source: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = _now()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM redemptions WHERE redemption_id = ?",
                    (redemption_id,),
                ).fetchone()
                if row is None or (customer_id and row["customer_id"] != customer_id):
                    raise PortalError("Redemption request not found.")
                if row["status"] == new_status:
                    conn.commit()
                    return self._redemption_dict(row, already=True)
                if row["status"] not in allowed_from:
                    raise PortalError(
                        f"This redemption is {row['status']} and cannot move to {new_status}."
                    )
                if release_points:
                    customer = conn.execute(
                        "SELECT * FROM customers WHERE customer_id = ?",
                        (row["customer_id"],),
                    ).fetchone()
                    if customer is None:
                        raise PortalError("Customer account not found.")
                    restored = round(float(customer["points"]) + float(row["points_spent"]), 2)
                    conn.execute(
                        "UPDATE customers SET points = ? WHERE customer_id = ?",
                        (restored, row["customer_id"]),
                    )
                    self._insert_ledger(
                        conn,
                        customer_id=row["customer_id"],
                        entry_type="release",
                        points=float(row["points_spent"]),
                        balance_after=restored,
                        reference_id=row["redemption_id"],
                        status="failed",
                        created_at=now,
                    )
                conn.execute(
                    """
                    UPDATE redemptions
                    SET status = ?, updated_at = ?, failure_reason = COALESCE(?, failure_reason),
                        confirmation_source = COALESCE(?, confirmation_source)
                    WHERE redemption_id = ? AND status = ?
                    """,
                    (
                        new_status,
                        now,
                        failure_reason,
                        confirmation_source,
                        redemption_id,
                        row["status"],
                    ),
                )
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM redemptions WHERE redemption_id = ?",
                    (redemption_id,),
                ).fetchone()
            except sqlite3.IntegrityError as exc:
                conn.rollback()
                current = conn.execute(
                    "SELECT * FROM redemptions WHERE redemption_id = ?",
                    (redemption_id,),
                ).fetchone()
                if current and current["status"] == new_status:
                    return self._redemption_dict(current, already=True)
                raise PortalError("Redemption update conflicted with another request.") from exc
            except Exception:
                conn.rollback()
                raise
        return self._redemption_dict(updated)

    # ------------------------------------------------------------------
    # Aggregated view for the portal UI
    # ------------------------------------------------------------------
    def get_summary(self, customer_id: str) -> Dict[str, Any]:
        customer = self.get_customer(customer_id)
        if customer is None:
            raise InvalidCredentialsError("Customer account not found.")
        active_claim = self.get_active_claim_for_customer(customer_id)
        balance = float(customer["points"])
        deposits = self.list_deposits(customer_id)
        return {
            "customer": customer,
            "points": round(balance, 2),
            "rupee_value": round(balance / CUSTOMER_POINTS_PER_RUPEE, 2),
            "redemption_threshold_points": REDEMPTION_THRESHOLD_POINTS,
            "redemption_value_rupees": REDEMPTION_VALUE_RUPEES,
            "points_per_rupee": CUSTOMER_POINTS_PER_RUPEE,
            "can_redeem": balance + 1e-9 >= REDEMPTION_THRESHOLD_POINTS,
            "points_to_redemption": round(
                max(0.0, REDEMPTION_THRESHOLD_POINTS - balance), 2
            ),
            "active_claim": active_claim,
            "session_status": active_claim["status"] if active_claim else "not_linked",
            "latest_deposit": deposits[0] if deposits else None,
            "deposits": deposits,
            "redemptions": self.list_redemptions(customer_id),
            "upi_note": (
                "100 points reserve a ₹10 UPI payment request. "
                "Opening the UPI link does not mean the bank has paid."
            ),
        }

    def list_recent_redemptions(self, limit: int = 8) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM redemptions ORDER BY created_at DESC LIMIT ?",
                (max(1, min(int(limit), 50)),),
            ).fetchall()
        return [self._redemption_dict(row) for row in rows]

    def operator_summary(self) -> Dict[str, Any]:
        """Laptop dashboard snapshot. Does not create or rotate a QR session."""
        now = _now()
        with self._lock, self._connect() as conn:
            self._expire_sessions(conn, now)
            conn.commit()
            session = conn.execute(
                """
                SELECT ms.*, c.name AS customer_name, c.points AS customer_points
                FROM machine_sessions ms
                LEFT JOIN customers c ON c.customer_id = ms.customer_id
                WHERE ms.machine_id = ? AND ms.status IN ('active', 'claimed')
                  AND ms.expires_at > ?
                ORDER BY ms.created_at DESC LIMIT 1
                """,
                (MACHINE_ID, now),
            ).fetchone()
            latest = conn.execute(
                """
                SELECT cd.*, c.name AS customer_name
                FROM customer_deposits cd
                JOIN customers c ON c.customer_id = cd.customer_id
                ORDER BY cd.created_at DESC LIMIT 1
                """
            ).fetchone()
            totals = conn.execute(
                """
                SELECT COALESCE(SUM(points_awarded), 0) AS points,
                       COUNT(*) AS deposits
                FROM customer_deposits
                WHERE is_demo = 0
                """
            ).fetchone()
            ledger = conn.execute(
                """
                SELECT ledger_id, customer_id, entry_type, points, balance_after,
                       reference_id, status, created_at
                FROM wallet_ledger
                ORDER BY created_at DESC LIMIT 8
                """
            ).fetchall()
        session_payload = None
        if session is not None:
            session_payload = self._session_dict(session, now)
            if "customer_points" in session.keys():
                session_payload["customer_points"] = (
                    round(float(session["customer_points"]), 2)
                    if session["customer_points"] is not None
                    else None
                )
        latest_payload = None
        if latest is not None:
            latest_payload = self._deposit_dict(latest)
            latest_payload["customer_name"] = latest["customer_name"]
        return {
            "machine_id": MACHINE_ID,
            "session": session_payload,
            "latest_reward": latest_payload,
            "total_points_issued": round(float(totals["points"]), 2),
            "total_reward_deposits": int(totals["deposits"]),
            "redemptions": self.list_recent_redemptions(),
            "recent_transactions": [dict(row) for row in ledger],
            "redemption_threshold_points": REDEMPTION_THRESHOLD_POINTS,
            "redemption_value_rupees": REDEMPTION_VALUE_RUPEES,
            "bank_settlement": False,
        }

    # ------------------------------------------------------------------
    # Demo account seeding (explicit command only)
    # ------------------------------------------------------------------
    def seed_demo_customer(self) -> Dict[str, Any]:
        """Create the demo login and clearly-labelled demo deposits.

        Idempotent: running it again does not duplicate the account or the
        seeded deposit history. Demo deposits are stored with ``is_demo=1``
        and never appear in the machine ledger.
        """
        customer = self.authenticate(DEMO_CUSTOMER_PHONE, DEMO_CUSTOMER_PASSWORD)
        if customer is None:
            existing = None
            with self._lock, self._connect() as conn:
                existing = conn.execute(
                    "SELECT * FROM customers WHERE phone = ?",
                    (normalize_phone(DEMO_CUSTOMER_PHONE),),
                ).fetchone()
            if existing is None:
                customer = self.register_customer(
                    DEMO_CUSTOMER_PHONE,
                    DEMO_CUSTOMER_NAME,
                    DEMO_CUSTOMER_PASSWORD,
                    is_demo=True,
                )
            else:
                customer = self._public_customer(existing)

        customer_id = customer["customer_id"]
        with self._lock, self._connect() as conn:
            count = conn.execute(
                "SELECT COUNT(*) AS c FROM customer_deposits WHERE customer_id = ?",
                (customer_id,),
            ).fetchone()["c"]
        if count:
            return {"created": False, "customer": self.get_customer(customer_id)}

        blueprint = [
            ("PET", 30.0, 6), ("HDPE", 40.0, 6), ("PP", 25.0, 5),
            ("LDPE", 20.0, 5), ("PS", 15.0, 4), ("PVC", 60.0, 4),
            ("PET", 25.0, 3), ("HDPE", 50.0, 2), ("PP", 35.0, 2),
            ("PET", 20.0, 1), ("LDPE", 25.0, 1), ("HDPE", 30.0, 0),
        ]
        now = _now()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                total = 0.0
                for index, (polymer, weight_g, days_ago) in enumerate(blueprint):
                    meta = POLYMER_MARKET_RATES[polymer]
                    reward = round(
                        meta["base_reward"] + (weight_g / 1000.0) * meta["rate_per_kg"], 2
                    )
                    points = calculate_customer_points(polymer, weight_g, reward)
                    total += points
                    conn.execute(
                        """
                        INSERT INTO customer_deposits
                            (customer_id, transaction_id, machine_id, polymer_code,
                             weight_grams, reward_amount, points_awarded, is_demo, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                        """,
                        (
                            customer_id,
                            f"DEMO-CUST-{index + 1:02d}",
                            MACHINE_ID,
                            polymer,
                            weight_g,
                            reward,
                            points,
                            now - days_ago * 86400 - index * 60,
                        ),
                    )
                conn.execute(
                    "UPDATE customers SET points = ? WHERE customer_id = ?",
                    (round(total, 2), customer_id),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        logger.info("Seeded demo customer %s with %.2f points.", customer_id, total)
        return {
            "created": True,
            "customer": self.get_customer(customer_id),
            "seeded_deposits": len(blueprint),
        }
