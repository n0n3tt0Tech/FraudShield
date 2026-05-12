#!/usr/bin/env python3
"""
Create cards + auth_failure_logs + card_usage, add pan_last_four to cards, seed sample cards.
Run once (or idempotent CREATE IF NOT EXISTS / ALTER).
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone

from card_auth import get_card_salt, hash_pan, hash_cvv

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DEFAULT_DB = os.path.join(PROJECT_ROOT, "transactions.db")

# Well-known test PANs (pass Luhn). Do not use in production.
SEED_CARDS = [
    ("U1", "4111111111111111", "Ali Khan", 12, 2028, "Visa"),
    ("U1", "5555555555554444", "Ali Khan", 11, 2027, "Mastercard"),
    ("U2", "378282246310005", "Sara Ahmed", 9, 2029, "Amex"),
    ("U3", "4242424242424242", "Test User Three", 3, 2026, "Visa"),
    ("U4", "5105105105105100", "Test User Four", 6, 2030, "Mastercard"),
    ("U5", "371449635398431", "Test User Five", 1, 2028, "Amex"),
    ("U10", "4012888888881881", "Test User Ten", 8, 2027, "Visa"),
    ("U12", "2223003122003222", "Test User Twelve", 4, 2029, "Mastercard"),
    ("U19", "4000000000000002", "Business Man", 12, 2030, "Visa"),
]

CVV_BY_LAST4 = {
    "1111": "123",
    "4444": "456",
    "0005": "7374",
    "4242": "999",
    "5100": "010",
    "8431": "888",
    "1881": "321",
    "3222": "654",
    "0002": "777",
}


def _ensure_pan_last_four_column(conn: sqlite3.Connection) -> None:
    cur = conn.execute("PRAGMA table_info(cards)")
    cols = {row[1] for row in cur.fetchall()}
    if "pan_last_four" not in cols:
        conn.execute("ALTER TABLE cards ADD COLUMN pan_last_four TEXT")


def main() -> int:
    db_path = os.environ.get("TRANSACTIONS_DB", DEFAULT_DB)
    salt = get_card_salt()
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cards (
                card_id          TEXT PRIMARY KEY,
                user_id          TEXT NOT NULL,
                card_number_hash TEXT NOT NULL UNIQUE,
                cardholder_name  TEXT NOT NULL,
                expiry_month     INTEGER NOT NULL,
                expiry_year      INTEGER NOT NULL,
                cvv_hash         TEXT NOT NULL,
                card_type        TEXT NOT NULL CHECK(card_type IN ('Visa','Mastercard','Amex')),
                is_active        INTEGER NOT NULL DEFAULT 1,
                created_at       TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS auth_failure_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                card_number_hash TEXT,
                reason_code TEXT,
                attempted_at TEXT
            );

            CREATE TABLE IF NOT EXISTS card_usage (
                card_id TEXT PRIMARY KEY,
                first_seen TEXT NOT NULL
            );
            """
        )
        _ensure_pan_last_four_column(conn)
        conn.commit()

        created = datetime.now(timezone.utc).isoformat()
        print("Seeding cards (masked PAN shown; values stored as SHA-256 hashes)...\n")

        for user_id, pan, name, em, ey, ctype in SEED_CARDS:
            last4 = pan[-4:]
            cvv = CVV_BY_LAST4.get(last4, "123")
            pan_hash = hash_pan(salt, pan)
            cvv_h = hash_cvv(salt, cvv)
            card_id = f"seed_{user_id}_{last4}"
            masked = f"**** **** **** {last4}"
            try:
                conn.execute(
                    """
                    INSERT INTO cards (
                        card_id, user_id, card_number_hash, cardholder_name,
                        expiry_month, expiry_year, cvv_hash, card_type, is_active,
                        created_at, pan_last_four
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (card_id, user_id, pan_hash, name, em, ey, cvv_h, ctype, created, last4),
                )
                print(f"  {masked}  |  {ctype:12}  |  {name}  |  user={user_id}  |  cvv={cvv} (hashed)")
            except sqlite3.IntegrityError:
                print(f"  (skip duplicate) {masked}  user={user_id}")
        conn.commit()
        print(f"\nDone. Database: {db_path}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
