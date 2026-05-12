"""
Card registration and admin helpers. Uses card_auth for hashing and Luhn.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone

from card_auth import get_card_salt, hash_pan, hash_cvv, luhn_check, normalize_pan


def register_card(
    user_id,
    card_number,
    cardholder_name,
    expiry_month,
    expiry_year,
    cvv,
    card_type,
    db_path: str,
) -> dict:
    if card_type not in ("Visa", "Mastercard", "Amex"):
        return {"ok": False, "error": "card_type must be Visa, Mastercard, or Amex"}

    pan = normalize_pan(card_number)
    if not luhn_check(pan):
        return {"ok": False, "error": "invalid_card_number_luhn"}

    salt = get_card_salt()
    pan_hash = hash_pan(salt, pan)
    cvv_h = hash_cvv(salt, str(cvv).strip())
    last4 = pan[-4:] if len(pan) >= 4 else pan
    card_id = str(uuid.uuid4())
    created = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO cards (
                card_id, user_id, card_number_hash, cardholder_name,
                expiry_month, expiry_year, cvv_hash, card_type, is_active,
                created_at, pan_last_four
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                card_id,
                user_id,
                pan_hash,
                str(cardholder_name).strip(),
                int(expiry_month),
                int(expiry_year),
                cvv_h,
                card_type,
                created,
                last4,
            ),
        )
        conn.commit()
    except sqlite3.IntegrityError as e:
        return {"ok": False, "error": str(e)}
    finally:
        conn.close()

    return {"ok": True, "card_id": card_id, "masked_pan": _mask_last4(last4)}


def _mask_last4(last4: str) -> str:
    return f"**** **** **** {last4}"


def block_card(card_id: str, db_path: str) -> dict:
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.execute(
            "UPDATE cards SET is_active = 0 WHERE card_id = ?",
            (card_id,),
        )
        conn.commit()
        if cur.rowcount == 0:
            return {"ok": False, "error": "card_not_found"}
        return {"ok": True}
    finally:
        conn.close()


def list_cards_for_user(user_id: str, db_path: str) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT card_id, card_type, is_active, expiry_month, expiry_year, pan_last_four
            FROM cards
            WHERE user_id = ?
            ORDER BY created_at
            """,
            (user_id,),
        ).fetchall()
    finally:
        conn.close()

    out = []
    for r in rows:
        last4 = r["pan_last_four"] or "????"
        out.append(
            {
                "card_id": r["card_id"],
                "masked_number": _mask_last4(str(last4)),
                "card_type": r["card_type"],
                "is_active": bool(r["is_active"]),
                "expiry_month": r["expiry_month"],
                "expiry_year": r["expiry_year"],
            }
        )
    return out
