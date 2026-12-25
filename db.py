"""SQLite persistence layer for BillSage electricity bill records."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tariff_rules import audit_bill

DB_PATH: Path = Path(__file__).resolve().parent / "bills.db"

# Three realistic Telangana domestic (Hyderabad TGERC LT-I(B)(i)) bills seeded
# automatically when the database is empty so charts and spike baselines work
# immediately on first load. Totals include TGERC Customer Charge (Rs. 90 for
# 101-200 units) and Electricity Duty (Rs. 0.06/unit).
SEED_BILLS: list[dict[str, Any]] = [
    {
        "billing_month": "2026-01",
        "prev_reading": 4120.0,
        "curr_reading": 4285.0,
        "units": 165.0,
        "energy_charge": 652.00,  # LT-I(B)(i): 100*3.40 + 65*4.80
        "fixed_charge": 50.00,
        "total_amount": 801.90,   # 652.00 + 50.00 + 90.00 (cust) + 9.90 (ED)
    },
    {
        "billing_month": "2026-02",
        "prev_reading": 4285.0,
        "curr_reading": 4460.0,
        "units": 175.0,
        "energy_charge": 700.00,  # LT-I(B)(i): 100*3.40 + 75*4.80
        "fixed_charge": 50.00,
        "total_amount": 850.50,   # 700.00 + 50.00 + 90.00 (cust) + 10.50 (ED)
    },
    {
        "billing_month": "2026-03",
        "prev_reading": 4460.0,
        "curr_reading": 4650.0,
        "units": 190.0,
        "energy_charge": 772.00,  # LT-I(B)(i): 100*3.40 + 90*4.80
        "fixed_charge": 50.00,
        "total_amount": 923.40,   # 772.00 + 50.00 + 90.00 (cust) + 11.40 (ED)
    },
]


@contextmanager
def _connect(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Create the bills table if needed and seed 3 sample bills when empty."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                billing_month TEXT NOT NULL,
                prev_reading REAL NOT NULL,
                curr_reading REAL NOT NULL,
                units REAL NOT NULL,
                energy_charge REAL NOT NULL,
                fixed_charge REAL NOT NULL,
                total_amount REAL NOT NULL,
                flags_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
            """
        )
        row = conn.execute("SELECT COUNT(*) AS cnt FROM bills").fetchone()
        if row is not None and row["cnt"] == 0:
            prior_seeded: list[dict[str, Any]] = []
            for seed in SEED_BILLS:
                audit_result = audit_bill(seed, prior_bills=prior_seeded)
                now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute(
                    """
                    INSERT INTO bills (
                        billing_month,
                        prev_reading,
                        curr_reading,
                        units,
                        energy_charge,
                        fixed_charge,
                        total_amount,
                        flags_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seed["billing_month"],
                        float(seed["prev_reading"]),
                        float(seed["curr_reading"]),
                        float(seed["units"]),
                        float(seed["energy_charge"]),
                        float(seed["fixed_charge"]),
                        float(seed["total_amount"]),
                        json.dumps(audit_result["flags"]),
                        now_iso,
                    ),
                )
                prior_seeded.append(seed)
        conn.commit()


def insert_bill(
    bill_data: dict[str, Any],
    flags: list[dict[str, Any]],
    db_path: Path | str = DB_PATH,
) -> int:
    """Insert a newly audited bill record and return its row ID."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO bills (
                billing_month,
                prev_reading,
                curr_reading,
                units,
                energy_charge,
                fixed_charge,
                total_amount,
                flags_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(bill_data["billing_month"]).strip(),
                float(bill_data["prev_reading"]),
                float(bill_data["curr_reading"]),
                float(bill_data["units"]),
                float(bill_data["energy_charge"]),
                float(bill_data["fixed_charge"]),
                float(bill_data["total_amount"]),
                json.dumps(flags),
                now_iso,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_all_bills(db_path: Path | str = DB_PATH) -> list[dict[str, Any]]:
    """Return all saved bill records ordered chronologically by billing_month."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                billing_month,
                prev_reading,
                curr_reading,
                units,
                energy_charge,
                fixed_charge,
                total_amount,
                flags_json,
                created_at
            FROM bills
            ORDER BY billing_month ASC, id ASC
            """
        ).fetchall()

    bills: list[dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        try:
            record["flags"] = json.loads(record["flags_json"])
        except (TypeError, json.JSONDecodeError):
            record["flags"] = []
        bills.append(record)
    return bills


def get_prior_bills(
    before_month: str | None = None,
    exclude_id: int | None = None,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Return prior bills for month-over-month spike comparison."""
    all_bills = get_all_bills(db_path=db_path)
    prior: list[dict[str, Any]] = []
    for bill in all_bills:
        if exclude_id is not None and bill["id"] == exclude_id:
            continue
        if before_month and str(bill["billing_month"]) >= str(before_month):
            continue
        prior.append(bill)
    return prior


def delete_bill(bill_id: int, db_path: Path | str = DB_PATH) -> bool:
    """Delete a bill record by ID. Returns True if a row was removed."""
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM bills WHERE id = ?", (int(bill_id),))
        conn.commit()
        return cursor.rowcount > 0
