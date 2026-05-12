#!/usr/bin/env python3
"""
One-time: rebuild `transactions` so rows are stored in order of
user_id (case-insensitive), then timestamp, then old id.

Stop Flask before running. A .bak copy of the DB is created first.

After rebuild, `id` increases in that global sort order (U1's rows then U2's, etc.),
while all API queries already use datetime(timestamp) for per-user "last N".
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DEFAULT_DB = os.path.join(PROJECT_ROOT, "transactions.db")

DDL = """
CREATE TABLE transactions_new (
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
"""

COLS = (
    "transaction_id, user_id, amount, timestamp, transaction_channel, "
    "payment_method, merchant_category, device_type, device_location, "
    "transaction_ip_address_location, transaction_frequency, "
    "avg_transaction_amount_used, avg_transaction_frequency_used, "
    "avg_transaction_amount_next, avg_transaction_frequency_next, "
    "legit_count_next, reconstruction_error, threshold, "
    "is_anomaly, confirmed_legit, top_features"
)

INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_tx_user_id_id ON transactions(user_id, id DESC)",
    "CREATE INDEX IF NOT EXISTS idx_tx_user_time ON transactions(user_id, timestamp)",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Reorder transactions table by user + time.")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--dry-run", action="store_true", help="Print plan only")
    args = ap.parse_args()

    if not os.path.isfile(args.db):
        print(f"Database not found: {args.db}", flush=True)
        return 1

    bak = args.db + ".bak"
    if args.dry_run:
        print(f"Would copy {args.db} -> {bak}, then rebuild table.")
        return 0

    shutil.copy2(args.db, bak)
    print(f"Backup: {bak}")

    conn = sqlite3.connect(args.db)
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.executescript(DDL)
        conn.execute(
            f"""
            INSERT INTO transactions_new ({COLS})
            SELECT {COLS}
            FROM transactions
            ORDER BY user_id COLLATE NOCASE,
                     (timestamp IS NULL OR trim(COALESCE(timestamp, '')) = ''),
                     datetime(timestamp),
                     id
            """
        )
        conn.execute("DROP TABLE transactions")
        conn.execute("ALTER TABLE transactions_new RENAME TO transactions")
        for stmt in INDEXES:
            conn.execute(stmt)
        conn.commit()
        n = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        print(f"Done. Row count: {n}")
        return 0
    except Exception as e:
        conn.rollback()
        print(f"Failed: {e}. Restore from {bak} if needed.", flush=True)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
