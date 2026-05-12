#!/usr/bin/env python3
"""
One-time backfill: copy historical transactions into transactions.db so
/predict and /transaction can use last-N history (same schema as Flask_api).

Training still uses legit_transactions.csv via train.py — this script does not
replace that pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
import uuid
from typing import Any, Iterable

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DEFAULT_DB = os.path.join(PROJECT_ROOT, "transactions.db")
DEFAULT_CSV = os.path.join(PROJECT_ROOT, "legit_transactions.csv")
DEFAULT_JSON = os.path.join(PROJECT_ROOT, "transaction_logs.json")

INIT_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT,
    user_id TEXT,
    amount REAL,
    timestamp TEXT,
    transaction_channel TEXT,
    payment_method TEXT,
    merchant_category TEXT,
    device_type TEXT,
    device_location TEXT,
    transaction_ip_address_location TEXT,
    transaction_frequency REAL,
    avg_transaction_amount_used REAL,
    avg_transaction_frequency_used REAL,
    avg_transaction_amount_next REAL,
    avg_transaction_frequency_next REAL,
    legit_count_next INTEGER,
    reconstruction_error REAL,
    threshold REAL,
    is_anomaly INTEGER,
    confirmed_legit INTEGER,
    top_features TEXT
);
CREATE INDEX IF NOT EXISTS idx_tx_user_id_id ON transactions(user_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_tx_user_time ON transactions(user_id, timestamp);
"""

INSERT_SQL = """
INSERT INTO transactions (
    transaction_id, user_id, amount, timestamp, transaction_channel,
    payment_method, merchant_category, device_type, device_location,
    transaction_ip_address_location, transaction_frequency,
    avg_transaction_amount_used, avg_transaction_frequency_used,
    avg_transaction_amount_next, avg_transaction_frequency_next,
    legit_count_next, reconstruction_error, threshold,
    is_anomaly, confirmed_legit, top_features
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(INIT_SQL)
    conn.commit()


def _f(row: dict, key: str, default: Any = None) -> Any:
    v = row.get(key)
    if v is None or v == "":
        return default
    return v


def _parse_float(s: Any, default: float = 0.0) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def _parse_int(s: Any, default: int | None = None) -> int | None:
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return default


def _opt_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def iter_csv_rows(path: str) -> Iterable[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def seed_from_csv(conn: sqlite3.Connection, path: str) -> int:
    rows = list(iter_csv_rows(path))
    if not rows:
        return 0

    has_fraud = "Fraud" in rows[0]
    out: list[tuple] = []
    for r in rows:
        if has_fraud:
            try:
                if int(float(r.get("Fraud") or 0)) != 0:
                    continue
            except (TypeError, ValueError):
                continue

        uid = _f(r, "User_ID")
        if not uid:
            continue

        amt = _parse_float(_f(r, "Transaction_Amount"), 0.0)
        ts = _f(r, "Timestamp", "")
        out.append(
            (
                str(uuid.uuid4()),
                uid,
                amt,
                ts,
                _f(r, "Transaction_Channel"),
                _f(r, "Payment_Method"),
                _f(r, "Merchant_Category"),
                _f(r, "Device_Type"),
                _f(r, "Device_Location"),
                _f(r, "Transaction_IP_Address_Location"),
                _parse_float(_f(r, "Transaction_Frequency"), 1.0),
                _parse_float(_f(r, "Avg_Transaction_Amount"), 0.0),
                _parse_float(_f(r, "Avg_Transaction_Frequency"), 1.0),
                _parse_float(_f(r, "Avg_Transaction_Amount"), 0.0),
                _parse_float(_f(r, "Avg_Transaction_Frequency"), 1.0),
                None,
                None,
                None,
                0,
                1,
                "[]",
            )
        )

    out.sort(key=lambda t: ((t[1] or ""), t[3] or ""))
    conn.executemany(INSERT_SQL, out)
    conn.commit()
    return len(out)


def seed_from_json(conn: sqlite3.Connection, path: str, skip_existing_ids: bool) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return 0

    existing: set[str] = set()
    if skip_existing_ids:
        cur = conn.execute("SELECT transaction_id FROM transactions WHERE transaction_id IS NOT NULL")
        existing = {row[0] for row in cur if row[0]}

    batch: list[tuple] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        tid = entry.get("transaction_id")
        if tid and tid in existing:
            continue
        if tid:
            existing.add(tid)

        batch.append(
            (
                tid or str(uuid.uuid4()),
                entry.get("user_id"),
                _parse_float(entry.get("amount"), 0.0),
                str(entry.get("timestamp") or ""),
                entry.get("transaction_channel"),
                entry.get("payment_method"),
                entry.get("merchant_category"),
                entry.get("device_type"),
                entry.get("device_location"),
                entry.get("transaction_ip_address_location"),
                _parse_float(entry.get("transaction_frequency"), 1.0),
                _parse_float(entry.get("avg_transaction_amount_used"), 0.0),
                _parse_float(entry.get("avg_transaction_frequency_used"), 1.0),
                _parse_float(entry.get("avg_transaction_amount_next"), 0.0),
                _parse_float(entry.get("avg_transaction_frequency_next"), 1.0),
                _parse_int(entry.get("legit_count_next"), None),
                _opt_float(entry.get("reconstruction_error")),
                _opt_float(entry.get("threshold")),
                1 if entry.get("is_anomaly") else 0,
                1 if entry.get("confirmed_legit") else 0,
                json.dumps(entry.get("top_features") or []),
            )
        )

    conn.executemany(INSERT_SQL, batch)
    conn.commit()
    return len(batch)


def main() -> int:
    p = argparse.ArgumentParser(description="Backfill transactions.db from CSV and/or JSON logs.")
    p.add_argument("--db", default=DEFAULT_DB, help="SQLite database path")
    p.add_argument("--csv", default=DEFAULT_CSV, help="legit_transactions.csv path")
    p.add_argument("--json", default=DEFAULT_JSON, help="transaction_logs.json path")
    p.add_argument("--no-csv", action="store_true", help="Skip CSV import")
    p.add_argument("--no-json", action="store_true", help="Skip JSON import")
    p.add_argument("--clear", action="store_true", help="DELETE all rows from transactions before import")
    args = p.parse_args()

    conn = _connect(args.db)
    try:
        init_schema(conn)
        if args.clear:
            conn.execute("DELETE FROM transactions")
            conn.commit()
            print("Cleared table transactions.")

        n_csv = 0
        if not args.no_csv and os.path.exists(args.csv):
            n_csv = seed_from_csv(conn, args.csv)
            print(f"Imported {n_csv} rows from {args.csv}")
        elif not args.no_csv:
            print(f"CSV not found, skipped: {args.csv}", file=sys.stderr)

        n_json = 0
        if not args.no_json and os.path.exists(args.json):
            n_json = seed_from_json(conn, args.json, skip_existing_ids=True)
            print(f"Imported {n_json} rows from {args.json}")
        elif not args.no_json:
            print(f"JSON not found, skipped: {args.json}", file=sys.stderr)

        total = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        print(f"Total rows in DB: {total}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
