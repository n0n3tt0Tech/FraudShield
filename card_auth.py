"""
Card authentication (Layer 1). No Flask imports.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from datetime import datetime, timezone

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRANSACTIONS_DB = os.path.join(_PROJECT_ROOT, "transactions.db")


def get_card_salt() -> str:
    return os.environ.get("CARD_SALT", "fyp_default_salt_2024")


def normalize_pan(card_number: str) -> str:
    return "".join(c for c in str(card_number) if c.isdigit())


def hash_pan(salt: str, pan_digits: str) -> str:
    payload = f"{salt}:{pan_digits}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_cvv(salt: str, cvv: str) -> str:
    payload = f"{salt}:{cvv}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def luhn_check(card_number: str) -> bool:
    digits = normalize_pan(card_number)
    if len(digits) < 2:
        return False
    total = 0
    reverse = digits[::-1]
    for i, ch in enumerate(reverse):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _normalize_name(name: str) -> str:
    return " ".join(str(name or "").lower().split())


def _is_expired(expiry_month: int, expiry_year: int, now: datetime | None = None) -> bool:
    now = now or datetime.now(timezone.utc)
    # Card valid through end of expiry month
    if expiry_month < 1 or expiry_month > 12:
        return True
    y, m = now.year, now.month
    if expiry_year < y:
        return True
    if expiry_year == y and expiry_month < m:
        return True
    return False


def authenticate_card(
    card_number,
    cardholder_name,
    expiry_month,
    expiry_year,
    cvv,
    db_path: str | None = None,
) -> dict:
    if db_path is None:
        db_path = DEFAULT_TRANSACTIONS_DB
    salt = get_card_salt()
    pan_digits = normalize_pan(card_number)

    try:
        in_em = int(expiry_month)
        in_ey = int(expiry_year)
    except (TypeError, ValueError):
        return {
            "authenticated": False,
            "reason": "invalid_expiry",
            "code": "EXPIRY_INVALID",
        }

    if not luhn_check(card_number):
        return {
            "authenticated": False,
            "reason": "invalid_card_number",
            "code": "LUHN_FAIL",
        }

    pan_hash = hash_pan(salt, pan_digits)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            """
            SELECT card_id, user_id, cardholder_name, expiry_month, expiry_year,
                   cvv_hash, card_type, is_active
            FROM cards
            WHERE card_number_hash = ?
            """,
            (pan_hash,),
        ).fetchone()

        if row is None:
            return {
                "authenticated": False,
                "reason": "card_not_found",
                "code": "CARD_NOT_FOUND",
            }

        if int(row["is_active"]) == 0:
            return {
                "authenticated": False,
                "reason": "card_blocked",
                "code": "CARD_BLOCKED",
            }

        db_em = int(row["expiry_month"])
        db_ey = int(row["expiry_year"])

        # User-supplied expiry must match the stored card record.
        if in_em != db_em or in_ey != db_ey:
            return {
                "authenticated": False,
                "reason": "expiry_mismatch",
                "code": "EXPIRY_MISMATCH",
            }

        if _is_expired(db_em, db_ey):
            return {
                "authenticated": False,
                "reason": "card_expired",
                "code": "CARD_EXPIRED",
            }

        if _normalize_name(cardholder_name) != _normalize_name(row["cardholder_name"]):
            return {
                "authenticated": False,
                "reason": "name_mismatch",
                "code": "NAME_MISMATCH",
            }

        cvv_h = hash_cvv(salt, str(cvv).strip())
        if cvv_h != row["cvv_hash"]:
            return {
                "authenticated": False,
                "reason": "invalid_cvv",
                "code": "CVV_MISMATCH",
            }

        return {
            "authenticated": True,
            "card_id": row["card_id"],
            "card_type": row["card_type"],
            "user_id": row["user_id"],
            "code": "AUTH_OK",
        }
    finally:
        conn.close()


def log_auth_failure(card_number_hash: str, reason_code: str, db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO auth_failure_logs (card_number_hash, reason_code, attempted_at)
            VALUES (?, ?, ?)
            """,
            (
                card_number_hash,
                reason_code,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def is_card_new(card_id: str, db_path: str) -> int:
    """Return 1 if card_id has no row in card_usage yet, else 0."""
    conn = sqlite3.connect(db_path)
    try:
        r = conn.execute(
            "SELECT 1 FROM card_usage WHERE card_id = ? LIMIT 1",
            (card_id,),
        ).fetchone()
        return 0 if r else 1
    finally:
        conn.close()


def mark_card_used(card_id: str, db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            INSERT OR IGNORE INTO card_usage (card_id, first_seen)
            VALUES (?, ?)
            """,
            (card_id, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()
