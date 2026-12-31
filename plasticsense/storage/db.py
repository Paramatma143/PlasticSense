"""
Lightweight SQLite-backed Local Storage Layer for PlasticSense.

Single Source of Truth for all plastic waste processing transactions,
real-time dashboard aggregations, polymer distributions, and 7-day trends.
"""

from __future__ import annotations

import datetime
import logging
import random
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from plasticsense.config import (
    BIN_DEFINITIONS,
    DB_PATH,
    LEGACY_BIN_ID_MAP,
    POLYMER_MARKET_RATES,
)

logger = logging.getLogger("plasticsense.storage")


@dataclass
class ProcessedItemRecord:
    """Represents a single persisted plastic processing transaction."""
    id: Optional[int] = None
    transaction_id: str = ""
    timestamp: float = 0.0
    datetime_str: str = ""
    time_str: str = ""
    polymer_code: str = "PET"
    polymer_name: str = "Polyethylene Terephthalate"
    confidence: float = 0.90
    confidence_pct: str = "90.0%"
    weight_grams: float = 25.0
    weight_kg: float = 0.025
    category: str = "Mechanical"  # "Mechanical", "Chemical" or "Rejected"
    bin_id: str = "2"             # physical bin number ("1", "2" or "3")
    reward_amount: float = 1.13
    reward_formatted: str = "₹1.13"
    points: float = 0.0           # 1 point per ₹1 of reward
    is_demo: int = 0
    status: str = "COMPLETED"     # "COMPLETED" or "REJECTED"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StorageManager:
    """
    Robust SQLite storage manager acting as the Single Source of Truth
    for all plastic waste records and aggregate statistics.
    """

    def __init__(self, db_path: Optional[Union[str, Path]] = None, auto_seed_demo: bool = True) -> None:
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()
        if auto_seed_demo:
            self.seed_deterministic_demo_if_empty()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Creates the transaction table and performance indexes."""
        with self._lock, self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS processed_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id TEXT UNIQUE,
                    timestamp REAL NOT NULL,
                    datetime_str TEXT NOT NULL,
                    time_str TEXT NOT NULL,
                    polymer_code TEXT NOT NULL,
                    polymer_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    confidence_pct TEXT NOT NULL,
                    weight_grams REAL NOT NULL,
                    weight_kg REAL NOT NULL,
                    category TEXT NOT NULL,
                    bin_id TEXT NOT NULL,
                    reward_amount REAL NOT NULL,
                    reward_formatted TEXT NOT NULL,
                    points REAL DEFAULT 0,
                    is_demo INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'COMPLETED',
                    notes TEXT DEFAULT ''
                )
            """)
            # Earlier PlasticSense builds created a smaller ledger schema.
            # Migrate it in place so existing processing history remains
            # readable and current idempotent transactions can be recorded.
            existing_columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(processed_items)").fetchall()
            }
            migrations = {
                "transaction_id": "TEXT",
                "time_str": "TEXT",
                "confidence_pct": "TEXT",
                "is_demo": "INTEGER DEFAULT 0",
                "points": "REAL DEFAULT 0",
            }
            for column, definition in migrations.items():
                if column not in existing_columns:
                    conn.execute(f"ALTER TABLE processed_items ADD COLUMN {column} {definition}")

            conn.execute(
                "UPDATE processed_items SET transaction_id = 'LEGACY-' || id "
                "WHERE transaction_id IS NULL OR transaction_id = ''"
            )
            conn.execute(
                "UPDATE processed_items SET time_str = substr(datetime_str, 12, 5) "
                "WHERE time_str IS NULL OR time_str = ''"
            )
            conn.execute(
                "UPDATE processed_items SET confidence_pct = printf('%.1f%%', confidence * 100.0) "
                "WHERE confidence_pct IS NULL OR confidence_pct = ''"
            )
            conn.execute(
                "UPDATE processed_items SET status = 'COMPLETED' WHERE status = 'SUCCESS'"
            )
            # The machine has three physical bins now; legacy per-polymer bin
            # ids (BIN_4_LDPE, ...) are mapped onto the current bin numbers so
            # the history stays consistent with what the servo actually does.
            for legacy_bin, bin_id in LEGACY_BIN_ID_MAP.items():
                conn.execute(
                    "UPDATE processed_items SET bin_id = ? WHERE bin_id = ?",
                    (bin_id, legacy_bin),
                )
            # Points are awarded at 1 point per rupee; backfill the ledger so
            # the lifetime total on the LCD matches the recorded rewards.
            conn.execute(
                "UPDATE processed_items SET points = reward_amount "
                "WHERE points IS NULL OR points = 0"
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_processed_items_transaction_id "
                "ON processed_items(transaction_id)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON processed_items(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_polymer ON processed_items(polymer_code)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_category ON processed_items(category)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON processed_items(status)")
            conn.commit()
            logger.info("Initialized database schema at %s", self.db_path)

    def log_processed_item(self, record: ProcessedItemRecord) -> int:
        """
        Inserts exactly ONE completed plastic processing record.
        Enforces idempotency and unique transaction IDs.
        """
        if not record.timestamp:
            record.timestamp = time.time()
        
        dt = datetime.datetime.fromtimestamp(record.timestamp)
        if not record.datetime_str:
            record.datetime_str = dt.strftime("%Y-%m-%d %H:%M:%S")
        if not record.time_str:
            record.time_str = dt.strftime("%H:%M")
        if not record.confidence_pct:
            record.confidence_pct = f"{record.confidence * 100:.1f}%"
        if not record.reward_formatted:
            record.reward_formatted = f"₹{record.reward_amount:.2f}"
        if not record.transaction_id:
            record.transaction_id = f"TXN-{int(record.timestamp)}-{uuid.uuid4().hex[:6].upper()}"

        with self._lock, self._get_connection() as conn:
            # Check for existing transaction to prevent duplicates
            cur = conn.execute("SELECT id FROM processed_items WHERE transaction_id = ?", (record.transaction_id,))
            existing = cur.fetchone()
            if existing:
                logger.warning("Duplicate transaction ignored: %s", record.transaction_id)
                return existing["id"]

            cur = conn.execute("""
                INSERT INTO processed_items (
                    transaction_id, timestamp, datetime_str, time_str, polymer_code, polymer_name,
                    confidence, confidence_pct, weight_grams, weight_kg, category,
                    bin_id, reward_amount, reward_formatted, points, is_demo, status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.transaction_id,
                record.timestamp,
                record.datetime_str,
                record.time_str,
                record.polymer_code,
                record.polymer_name,
                record.confidence,
                record.confidence_pct,
                record.weight_grams,
                record.weight_kg,
                record.category,
                record.bin_id,
                record.reward_amount,
                record.reward_formatted,
                record.points,
                record.is_demo,
                record.status,
                record.notes,
            ))
            conn.commit()
            item_id = cur.lastrowid or 0
            logger.info(
                "Logged transaction #%d [%s]: %s (%.1fg, %s, %s)",
                item_id, record.transaction_id, record.polymer_code, record.weight_grams, record.category, record.reward_formatted
            )
            return item_id

    def get_today_summary(self) -> Dict[str, Any]:
        """
        Calculates today's totals strictly from completed records:
        - Plastic Collected Today = SUM(weight of today's completed records)
        - Cost Rewarded Today = SUM(reward of today's completed records)
        - Mechanical Waste = SUM(weight of today's Mechanical records)
        - Chemical Waste = SUM(weight of today's Chemical records)
        """
        now = datetime.datetime.now()
        start_of_day_ts = datetime.datetime(now.year, now.month, now.day, 0, 0, 0).timestamp()

        with self._lock, self._get_connection() as conn:
            cur = conn.execute("""
                SELECT 
                    COUNT(*) as total_items,
                    COALESCE(SUM(weight_kg), 0.0) as total_weight_kg,
                    COALESCE(SUM(weight_grams), 0.0) as total_weight_g,
                    COALESCE(SUM(reward_amount), 0.0) as total_reward,
                    COALESCE(SUM(points), 0.0) as total_points,
                    COALESCE(SUM(CASE WHEN category = 'Mechanical' THEN weight_kg ELSE 0.0 END), 0.0) as mech_weight_kg,
                    COALESCE(SUM(CASE WHEN category = 'Mechanical' THEN 1 ELSE 0 END), 0) as mech_count,
                    COALESCE(SUM(CASE WHEN category = 'Chemical' THEN weight_kg ELSE 0.0 END), 0.0) as chem_weight_kg,
                    COALESCE(SUM(CASE WHEN category = 'Chemical' THEN 1 ELSE 0 END), 0) as chem_count
                FROM processed_items
                WHERE timestamp >= ? AND status = 'COMPLETED'
            """, (start_of_day_ts,))
            row = cur.fetchone()

            cur_rejected = conn.execute("""
                SELECT COUNT(*) as rejected_items
                FROM processed_items
                WHERE timestamp >= ? AND status = 'REJECTED'
            """, (start_of_day_ts,))
            rejected_row = cur_rejected.fetchone()

        total_items = row["total_items"] if row else 0
        total_weight_kg = round(float(row["total_weight_kg"]), 3) if row else 0.0
        total_weight_g = round(float(row["total_weight_g"]), 1) if row else 0.0
        total_reward = round(float(row["total_reward"]), 2) if row else 0.0
        total_points = round(float(row["total_points"]), 2) if row else 0.0
        mech_weight_kg = round(float(row["mech_weight_kg"]), 3) if row else 0.0
        mech_count = int(row["mech_count"]) if row else 0
        chem_weight_kg = round(float(row["chem_weight_kg"]), 3) if row else 0.0
        chem_count = int(row["chem_count"]) if row else 0
        rejected_items = int(rejected_row["rejected_items"]) if rejected_row else 0

        mech_pct = round((mech_weight_kg / total_weight_kg * 100), 1) if total_weight_kg > 0 else 0.0
        chem_pct = round((chem_weight_kg / total_weight_kg * 100), 1) if total_weight_kg > 0 else 0.0

        return {
            "total_items": total_items,
            "total_weight_kg": total_weight_kg,
            "total_weight_g": total_weight_g,
            "total_reward": total_reward,
            "total_reward_formatted": f"₹{total_reward:.2f}",
            "total_points": total_points,
            "total_points_formatted": f"{total_points:.2f} pts",
            "rejected_items": rejected_items,
            "mechanical_weight_kg": mech_weight_kg,
            "mechanical_count": mech_count,
            "mechanical_percentage": mech_pct,
            "chemical_weight_kg": chem_weight_kg,
            "chemical_count": chem_count,
            "chemical_percentage": chem_pct,
        }

    def get_total_points(self) -> float:
        """Lifetime points earned (1 point per ₹1) across completed records.

        This is the value pushed to the ESP32 for display on the LCD.
        """
        with self._lock, self._get_connection() as conn:
            cur = conn.execute(
                "SELECT COALESCE(SUM(points), 0.0) as total_points "
                "FROM processed_items WHERE status = 'COMPLETED'"
            )
            row = cur.fetchone()
        return round(float(row["total_points"]), 2) if row else 0.0

    def get_polymer_distribution(self) -> Dict[str, Any]:
        """
        Calculates exact count and weight per polymer from completed records.
        Covers all 6 classes: PET, HDPE, PVC, LDPE, PP, PS.
        """
        all_polymers = ["PET", "HDPE", "PVC", "LDPE", "PP", "PS"]
        counts: Dict[str, int] = {p: 0 for p in all_polymers}
        weights_kg: Dict[str, float] = {p: 0.0 for p in all_polymers}
        colors: Dict[str, str] = {p: POLYMER_MARKET_RATES[p]["hex_color"] for p in all_polymers}

        with self._lock, self._get_connection() as conn:
            cur = conn.execute("""
                SELECT polymer_code, COUNT(*) as item_count, COALESCE(SUM(weight_kg), 0.0) as total_kg
                FROM processed_items
                WHERE status = 'COMPLETED'
                GROUP BY polymer_code
            """)
            for row in cur.fetchall():
                code = row["polymer_code"]
                if code in counts:
                    counts[code] = row["item_count"]
                    weights_kg[code] = round(float(row["total_kg"]), 3)

        total_items = sum(counts.values())
        total_weight_kg = round(sum(weights_kg.values()), 3)

        return {
            "labels": all_polymers,
            "counts": [counts[p] for p in all_polymers],
            "weights_kg": [weights_kg[p] for p in all_polymers],
            "colors": [colors[p] for p in all_polymers],
            "total_items": total_items,
            "total_weight_kg": total_weight_kg,
        }

    def get_category_distribution(self) -> Dict[str, Any]:
        """
        Calculates Mechanical vs Chemical breakdown from completed records.
        """
        counts = {"Mechanical": 0, "Chemical": 0}
        weights_kg = {"Mechanical": 0.0, "Chemical": 0.0}

        with self._lock, self._get_connection() as conn:
            cur = conn.execute("""
                SELECT category, COUNT(*) as item_count, COALESCE(SUM(weight_kg), 0.0) as total_kg
                FROM processed_items
                WHERE status = 'COMPLETED'
                GROUP BY category
            """)
            for row in cur.fetchall():
                cat = row["category"]
                if cat in counts:
                    counts[cat] = row["item_count"]
                    weights_kg[cat] = round(float(row["total_kg"]), 3)

        total_kg = weights_kg["Mechanical"] + weights_kg["Chemical"]
        mech_pct = round((weights_kg["Mechanical"] / total_kg * 100), 1) if total_kg > 0 else 0.0
        chem_pct = round((weights_kg["Chemical"] / total_kg * 100), 1) if total_kg > 0 else 0.0

        return {
            "labels": ["Mechanical Recycling", "Chemical Processing"],
            "counts": [counts["Mechanical"], counts["Chemical"]],
            "weights_kg": [weights_kg["Mechanical"], weights_kg["Chemical"]],
            "colors": ["#10B981", "#8B5CF6"],  # Emerald vs Purple
            "mechanical_kg": weights_kg["Mechanical"],
            "chemical_kg": weights_kg["Chemical"],
            "mechanical_percentage": mech_pct,
            "chemical_percentage": chem_pct,
        }

    def get_seven_day_trend(self) -> Dict[str, Any]:
        """
        Calculates seven-day collection trend from actual transaction timestamps and weights.
        Total = Mechanical + Chemical for each calendar day.
        """
        now = datetime.datetime.now()
        dates_list = []
        labels = []

        # Build list of 7 consecutive calendar days ending today
        for i in range(6, -1, -1):
            day = now - datetime.timedelta(days=i)
            day_str = day.strftime("%Y-%m-%d")
            dates_list.append(day_str)
            labels.append(day.strftime("%b %d"))

        daily_data = {d: {"total_kg": 0.0, "mech_kg": 0.0, "chem_kg": 0.0, "count": 0} for d in dates_list}

        start_ts = (now - datetime.timedelta(days=6)).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()

        with self._lock, self._get_connection() as conn:
            cur = conn.execute("""
                SELECT 
                    strftime('%Y-%m-%d', timestamp, 'unixepoch', 'localtime') as day_str,
                    COUNT(*) as item_count,
                    COALESCE(SUM(weight_kg), 0.0) as total_kg,
                    COALESCE(SUM(CASE WHEN category = 'Mechanical' THEN weight_kg ELSE 0.0 END), 0.0) as mech_kg,
                    COALESCE(SUM(CASE WHEN category = 'Chemical' THEN weight_kg ELSE 0.0 END), 0.0) as chem_kg
                FROM processed_items
                WHERE timestamp >= ? AND status = 'COMPLETED'
                GROUP BY day_str
            """, (start_ts,))
            for row in cur.fetchall():
                d_str = row["day_str"]
                if d_str in daily_data:
                    mech_val = round(float(row["mech_kg"]), 3)
                    chem_val = round(float(row["chem_kg"]), 3)
                    daily_data[d_str]["total_kg"] = round(mech_val + chem_val, 3)
                    daily_data[d_str]["mech_kg"] = mech_val
                    daily_data[d_str]["chem_kg"] = chem_val
                    daily_data[d_str]["count"] = row["item_count"]

        return {
            "dates": dates_list,
            "labels": labels,
            "total_weights_kg": [daily_data[d]["total_kg"] for d in dates_list],
            "mechanical_weights_kg": [daily_data[d]["mech_kg"] for d in dates_list],
            "chemical_weights_kg": [daily_data[d]["chem_kg"] for d in dates_list],
            "item_counts": [daily_data[d]["count"] for d in dates_list],
        }

    def get_recent_history(self, limit: int = 15) -> List[Dict[str, Any]]:
        """
        Returns the latest transactions with newest at the top.

        Completed and rejected items are both listed: a rejected item is a real
        intake (it was weighed and physically routed to the reject bin) and must
        be visible in the history, clearly distinguished from a successful
        recycling transaction.
        Columns: timestamp, time_str, polymer_type, confidence, weight, category, reward, status.
        """
        with self._lock, self._get_connection() as conn:
            cur = conn.execute("""
                SELECT id, transaction_id, timestamp, datetime_str, time_str, polymer_code, polymer_name,
                       confidence, confidence_pct, weight_grams, weight_kg, category, bin_id,
                       reward_amount, reward_formatted, points, is_demo, status
                FROM processed_items
                WHERE status IN ('COMPLETED', 'REJECTED')
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,))
            rows = cur.fetchall()

        history = []
        for r in rows:
            meta = POLYMER_MARKET_RATES.get(r["polymer_code"], {})
            is_rejected = r["status"] == "REJECTED"
            bin_definition = BIN_DEFINITIONS.get(str(r["bin_id"]), {})
            history.append({
                "id": r["id"],
                "transaction_id": r["transaction_id"],
                "timestamp": r["timestamp"],
                "datetime_str": r["datetime_str"],
                "time_str": r["time_str"],
                "polymer_code": r["polymer_code"],
                "polymer_name": r["polymer_name"],
                "polymer_color": meta.get("hex_color", "#10B981"),
                "confidence": round(float(r["confidence"]), 3),
                "confidence_pct": r["confidence_pct"],
                "weight_grams": round(float(r["weight_grams"]), 1),
                "weight_kg": round(float(r["weight_kg"]), 4),
                "weight_display": f"{r['weight_grams']:.1f} g",
                "category": r["category"],
                "category_badge_class": (
                    "badge-rejected"
                    if is_rejected
                    else "badge-mechanical"
                    if r["category"] == "Mechanical"
                    else "badge-chemical"
                ),
                "bin_id": r["bin_id"],
                "bin_label": bin_definition.get("label", f"Bin {r['bin_id']}"),
                "reward_amount": round(float(r["reward_amount"]), 2),
                "reward_formatted": r["reward_formatted"],
                "points": round(float(r["points"] or 0.0), 2),
                "is_demo": bool(r["is_demo"]),
                "status": r["status"],
                "is_rejected": is_rejected,
            })
        return history

    def clear_all_records(self) -> int:
        """
        Clears all processing records, resetting the dashboard to 0/empty state.
        """
        with self._lock, self._get_connection() as conn:
            cur = conn.execute("DELETE FROM processed_items")
            conn.commit()
            deleted_count = cur.rowcount
            logger.info("Cleared all records from database (%d rows deleted).", deleted_count)
            return deleted_count

    def count_records(self) -> int:
        """Returns total count of completed records."""
        with self._lock, self._get_connection() as conn:
            cur = conn.execute("SELECT COUNT(*) as c FROM processed_items WHERE status = 'COMPLETED'")
            return cur.fetchone()["c"]

    def count_rejected_records(self) -> int:
        """Returns total count of rejected (bin 3) records."""
        with self._lock, self._get_connection() as conn:
            cur = conn.execute("SELECT COUNT(*) as c FROM processed_items WHERE status = 'REJECTED'")
            return cur.fetchone()["c"]

    def seed_deterministic_demo_if_empty(self, force: bool = False) -> int:
        """
        Populates a deterministic, fixed baseline demo dataset for initial demonstration.
        Does NOT regenerate randomly or change on render.
        """
        with self._lock, self._get_connection() as conn:
            cur = conn.execute("SELECT COUNT(*) as c FROM processed_items")
            count = cur.fetchone()["c"]

        if count > 0 and not force:
            return count

        if force:
            self.clear_all_records()

        logger.info("Seeding deterministic baseline demo records...")
        now = datetime.datetime.now()

        # Fixed deterministic demonstration records (40 items spread across 7 days)
        # Fixed blueprint: (days_ago, hour, minute, polymer, weight_g, confidence)
        demo_blueprint = [
            # Day -6
            (6, 10, 15, "PET", 24.5, 0.94),
            (6, 11, 40, "HDPE", 45.2, 0.89),
            (6, 14, 20, "PP", 32.0, 0.91),
            (6, 16, 50, "LDPE", 14.8, 0.85),
            (6, 17, 30, "PET", 28.1, 0.96),

            # Day -5
            (5, 9, 30, "HDPE", 52.0, 0.92),
            (5, 11, 10, "PET", 22.4, 0.95),
            (5, 13, 45, "PVC", 65.0, 0.83),
            (5, 15, 20, "PP", 29.5, 0.88),
            (5, 17, 10, "PS", 18.0, 0.86),

            # Day -4
            (4, 10, 5, "PET", 31.2, 0.93),
            (4, 12, 30, "HDPE", 38.4, 0.90),
            (4, 14, 15, "PP", 35.0, 0.92),
            (4, 16, 40, "LDPE", 16.5, 0.87),

            # Day -3
            (3, 9, 45, "PET", 26.8, 0.97),
            (3, 11, 20, "HDPE", 48.0, 0.91),
            (3, 13, 50, "PP", 24.2, 0.89),
            (3, 15, 30, "PS", 21.0, 0.84),
            (3, 17, 00, "PVC", 58.5, 0.82),

            # Day -2
            (2, 10, 20, "PET", 29.0, 0.95),
            (2, 12, 10, "HDPE", 42.1, 0.93),
            (2, 14, 00, "PP", 33.6, 0.90),
            (2, 16, 15, "LDPE", 12.0, 0.88),
            (2, 17, 45, "PET", 25.4, 0.96),

            # Day -1
            (1, 9, 15, "HDPE", 55.0, 0.94),
            (1, 11, 00, "PET", 27.5, 0.92),
            (1, 13, 30, "PP", 31.0, 0.89),
            (1, 15, 45, "PVC", 62.0, 0.85),
            (1, 17, 20, "PS", 19.5, 0.87),

            # Today (Earlier today so new real items always appear newest at the top)
            (0, None, 180, "PET", 24.6, 0.877),   # 180 mins ago
            (0, None, 120, "HDPE", 44.0, 0.925),  # 120 mins ago
            (0, None, 60, "PP", 30.5, 0.912),     # 60 mins ago
            (0, None, 25, "PET", 28.0, 0.948),    # 25 mins ago
        ]

        seeded_count = 0
        for item in demo_blueprint:
            days_ago, hour, minute, poly, w_g, conf = item
            poly_meta = POLYMER_MARKET_RATES[poly]

            if days_ago > 0:
                item_date = (now - datetime.timedelta(days=days_ago)).replace(
                    hour=hour, minute=minute, second=0, microsecond=0
                )
            else:
                # Today: strictly past minutes
                item_date = now - datetime.timedelta(minutes=minute)

            ts = item_date.timestamp()
            dt_str = item_date.strftime("%Y-%m-%d %H:%M:%S")
            t_str = item_date.strftime("%H:%M")

            w_kg = round(w_g / 1000.0, 4)
            rate = poly_meta["rate_per_kg"]
            base_r = poly_meta["base_reward"]
            reward_val = round(base_r + (w_kg * rate), 2)

            rec = ProcessedItemRecord(
                transaction_id=f"DEMO-{int(ts)}-{poly}",
                timestamp=ts,
                datetime_str=dt_str,
                time_str=t_str,
                polymer_code=poly,
                polymer_name=poly_meta["name"],
                confidence=conf,
                confidence_pct=f"{conf * 100:.1f}%",
                weight_grams=w_g,
                weight_kg=w_kg,
                category=poly_meta["category"],
                bin_id=poly_meta["bin_id"],
                reward_amount=reward_val,
                reward_formatted=f"₹{reward_val:.2f}",
                points=reward_val,
                is_demo=1,
                status="COMPLETED",
                notes="Deterministic Demo Baseline Record",
            )
            self.log_processed_item(rec)
            seeded_count += 1

        logger.info("Successfully seeded %d deterministic demo records.", seeded_count)
        return seeded_count
