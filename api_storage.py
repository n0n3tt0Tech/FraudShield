import csv
import json
import os
import sqlite3
from datetime import datetime, timezone
import uuid

import pandas as pd


# IMPORTANT:
# We treat the SQLite autoincrement `id` as the source of truth for "latest"
# because requests can submit historical timestamps (backdated txns).
# This keeps "last 10" features aligned with the most recently *ingested* rows.
SQL_ORDER_USER_RECENT_FIRST = "id DESC"
SQL_ORDER_LOGS_CHRONO = "id ASC"


def _normalize_sqlite_timestamp(value) -> str | None:
    """Normalize timestamps to 'YYYY-MM-DD HH:MM:SS' so SQLite datetime() sorts reliably."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        dt = pd.to_datetime(raw, errors="coerce", utc=False)
    except Exception:
        return raw
    try:
        if pd.isna(dt):
            return raw
    except Exception:
        pass
    try:
        return dt.to_pydatetime().strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        try:
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return raw


def get_db_conn(db_path):
    """Return a SQLite connection with row factory."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _csv_fingerprint(path: str) -> str | None:
    if not path or not os.path.exists(path):
        return None
    try:
        st = os.stat(path)
        return f"{int(st.st_mtime_ns)}:{int(st.st_size)}"
    except Exception:
        return None


def _replace_db_transactions_from_legit_csv(conn: sqlite3.Connection, legit_csv_path: str) -> int:
    """Replace all rows in transactions table from legit_transactions.csv."""
    try:
        df = pd.read_csv(legit_csv_path)
    except Exception:
        return 0

    if df is None or len(df) == 0:
        conn.execute("DELETE FROM transactions")
        return 0

    if "Fraud" in df.columns:
        try:
            df = df[df["Fraud"] == 0].copy()
        except Exception:
            pass

    conn.execute("DELETE FROM transactions")

    out = []
    for _, r in df.iterrows():
        uid = r.get("User_ID")
        if uid is None or str(uid).strip() == "":
            continue
        try:
            amt = float(r.get("Transaction_Amount") or 0.0)
        except Exception:
            amt = 0.0

        ts = r.get("Timestamp")
        ts_norm = _normalize_sqlite_timestamp(ts)

        try:
            tfreq = float(r.get("Transaction_Frequency") or 1.0)
        except Exception:
            tfreq = 1.0
        try:
            avg_amt = float(r.get("Avg_Transaction_Amount") or 0.0)
        except Exception:
            avg_amt = 0.0
        try:
            avg_freq = float(r.get("Avg_Transaction_Frequency") or 1.0)
        except Exception:
            avg_freq = 1.0

        out.append(
            (
                str(uuid.uuid4()),
                str(uid),
                amt,
                ts_norm or "",
                r.get("Transaction_Channel"),
                r.get("Payment_Method"),
                r.get("Merchant_Category"),
                r.get("Device_Type"),
                r.get("Device_Location"),
                r.get("Transaction_IP_Address_Location"),
                tfreq,
                avg_amt,
                avg_freq,
                avg_amt,
                avg_freq,
                None,
                None,
                None,
                0,
                1,
                "[]",
            )
        )

    if not out:
        return 0

    conn.executemany(
        """
        INSERT INTO transactions (
            transaction_id, user_id, amount, timestamp, transaction_channel,
            payment_method, merchant_category, device_type, device_location,
            transaction_ip_address_location, transaction_frequency,
            avg_transaction_amount_used, avg_transaction_frequency_used,
            avg_transaction_amount_next, avg_transaction_frequency_next,
            legit_count_next, reconstruction_error, threshold,
            is_anomaly, confirmed_legit, top_features
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        out,
    )
    return len(out)


def init_db(db_path, db_lock, seed_csv_path: str | None = None):
    """Create SQLite schema for runtime transaction storage.

    If ``seed_csv_path`` is provided and points to legit_transactions.csv, the DB will be
    automatically re-seeded whenever that CSV changes (based on size+mtime fingerprint).
    """
    with db_lock:
        conn = get_db_conn(db_path)
        try:
            conn.execute(
                """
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
                    top_features TEXT,
                    otp_status TEXT,
                    training_quarantined INTEGER
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tx_user_id_id ON transactions(user_id, id DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tx_user_time ON transactions(user_id, timestamp)"
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_tx_transaction_id ON transactions(transaction_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
                """
            )

            try:
                cols = [r[1] for r in conn.execute("PRAGMA table_info(transactions)").fetchall()]
            except Exception:
                cols = []
            if "otp_status" not in cols:
                try:
                    conn.execute("ALTER TABLE transactions ADD COLUMN otp_status TEXT")
                except Exception:
                    pass

            if "training_quarantined" not in cols:
                try:
                    conn.execute("ALTER TABLE transactions ADD COLUMN training_quarantined INTEGER")
                except Exception:
                    pass

            if seed_csv_path:
                fp = _csv_fingerprint(seed_csv_path)
                if fp:
                    row = conn.execute(
                        "SELECT value FROM meta WHERE key = ?",
                        ("seed_legit_csv_fingerprint",),
                    ).fetchone()
                    prev = row[0] if row else None
                    if prev != fp:
                        _replace_db_transactions_from_legit_csv(conn, seed_csv_path)
                        conn.execute(
                            "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                            ("seed_legit_csv_fingerprint", fp),
                        )

            conn.commit()
        finally:
            conn.close()


def insert_log_into_db(entry: dict, db_path, db_lock):
    """Insert a transaction log row into SQLite."""
    with db_lock:
        conn = get_db_conn(db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO transactions (
                    transaction_id, user_id, amount, timestamp, transaction_channel,
                    payment_method, merchant_category, device_type, device_location,
                    transaction_ip_address_location, transaction_frequency,
                    avg_transaction_amount_used, avg_transaction_frequency_used,
                    avg_transaction_amount_next, avg_transaction_frequency_next,
                    legit_count_next, reconstruction_error, threshold,
                    is_anomaly, confirmed_legit, top_features, otp_status, training_quarantined
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.get("transaction_id"),
                    entry.get("user_id"),
                    entry.get("amount"),
                    _normalize_sqlite_timestamp(entry.get("timestamp")),
                    entry.get("transaction_channel"),
                    entry.get("payment_method"),
                    entry.get("merchant_category"),
                    entry.get("device_type"),
                    entry.get("device_location"),
                    entry.get("transaction_ip_address_location"),
                    entry.get("transaction_frequency"),
                    entry.get("avg_transaction_amount_used"),
                    entry.get("avg_transaction_frequency_used"),
                    entry.get("avg_transaction_amount_next"),
                    entry.get("avg_transaction_frequency_next"),
                    entry.get("legit_count_next"),
                    entry.get("reconstruction_error"),
                    entry.get("threshold"),
                    1 if entry.get("is_anomaly") else 0,
                    1 if entry.get("confirmed_legit") else 0,
                    json.dumps(entry.get("top_features", [])),
                    entry.get("otp_status"),
                    1 if entry.get("training_quarantined") else 0,
                ),
            )
            conn.commit()
        finally:
            conn.close()


def load_logs_from_db(db_path, db_lock, user_id=None):
    """Return logs from SQLite as dashboard-compatible dicts, ordered by time (oldest first)."""
    uid = (user_id or "").strip() or None
    with db_lock:
        conn = get_db_conn(db_path)
        try:
            sel = """
                SELECT
                    transaction_id, user_id, amount, timestamp, transaction_channel,
                    payment_method, merchant_category, device_type, device_location,
                    transaction_ip_address_location, transaction_frequency,
                    avg_transaction_amount_used, avg_transaction_frequency_used,
                    avg_transaction_amount_next, avg_transaction_frequency_next,
                    legit_count_next, reconstruction_error, threshold,
                    is_anomaly, confirmed_legit, top_features, otp_status, training_quarantined
                FROM transactions
            """
            if uid:
                rows = conn.execute(
                    sel + f" WHERE user_id = ? ORDER BY {SQL_ORDER_LOGS_CHRONO}",
                    (uid,),
                ).fetchall()
            else:
                rows = conn.execute(sel + f" ORDER BY {SQL_ORDER_LOGS_CHRONO}").fetchall()
        finally:
            conn.close()
    out = []
    for r in rows:
        try:
            top = json.loads(r["top_features"] or "[]")
        except Exception:
            top = []
        out.append(
            {
                "transaction_id": r["transaction_id"],
                "user_id": r["user_id"],
                "amount": r["amount"],
                "timestamp": r["timestamp"],
                "transaction_channel": r["transaction_channel"],
                "payment_method": r["payment_method"],
                "merchant_category": r["merchant_category"],
                "device_type": r["device_type"],
                "device_location": r["device_location"],
                "transaction_ip_address_location": r["transaction_ip_address_location"],
                "transaction_frequency": r["transaction_frequency"],
                "avg_transaction_amount_used": r["avg_transaction_amount_used"],
                "avg_transaction_frequency_used": r["avg_transaction_frequency_used"],
                "avg_transaction_amount_next": r["avg_transaction_amount_next"],
                "avg_transaction_frequency_next": r["avg_transaction_frequency_next"],
                "legit_count_next": r["legit_count_next"],
                "reconstruction_error": r["reconstruction_error"],
                "threshold": r["threshold"],
                "is_anomaly": bool(r["is_anomaly"]),
                "confirmed_legit": bool(r["confirmed_legit"]),
                "top_features": top,
                "otp_status": r["otp_status"],
                "training_quarantined": bool(r["training_quarantined"]) if r["training_quarantined"] is not None else False,
            }
        )
    return out


def load_logs(db_path, db_lock, log_path, user_id=None):
    """Load transaction logs from SQLite (primary store) with JSON fallback."""
    uid = (user_id or "").strip() or None
    logs = load_logs_from_db(db_path, db_lock, uid)
    if logs:
        return logs
    if not os.path.exists(log_path):
        return []
    try:
        with open(log_path, "r") as f:
            data = json.load(f)
    except Exception:
        return []
    if uid:
        data = [x for x in data if x.get("user_id") == uid]
    data.sort(key=lambda x: str(x.get("timestamp") or ""))
    return data


def save_log(entry, db_path, db_lock, log_path):
    """Persist a log entry in SQLite; mirror to JSON best-effort."""
    insert_log_into_db(entry, db_path, db_lock)
    logs = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "r") as f:
                logs = json.load(f)
        except Exception:
            logs = []
    logs.append(entry)
    try:
        with open(log_path, "w") as f:
            json.dump(logs, f, indent=4)
    except Exception:
        pass


def get_last_n_user_values_from_logs(user_id: str, key: str, db_path, db_lock, n: int = 10):
    """Return last N values for a given key from SQLite for a specific user."""
    if not user_id:
        return []
    allowed = {"payment_method", "merchant_category", "device_type", "device_location"}
    if key not in allowed:
        return []
    with db_lock:
        conn = get_db_conn(db_path)
        try:
            rows = conn.execute(
                f"""
                SELECT {key}
                FROM transactions
                WHERE user_id = ?
                  AND (is_anomaly = 0 OR confirmed_legit = 1 OR otp_status = 'verified')
                  AND (training_quarantined IS NULL OR training_quarantined = 0)
                ORDER BY {SQL_ORDER_USER_RECENT_FIRST}
                LIMIT ?
                """,
                (user_id, int(n)),
            ).fetchall()
        finally:
            conn.close()
    return [r[key] for r in rows if r[key] is not None]


def get_prior_db_transactions_for_user(user_id: str, db_path, db_lock, limit: int = 10):
    """Most recent rows already in DB for this user (newest first). Current request is not included yet."""
    if not user_id:
        return []
    with db_lock:
        conn = get_db_conn(db_path)
        try:
            rows = conn.execute(
                f"""
                SELECT id, transaction_id, amount, timestamp, transaction_channel,
                       payment_method, merchant_category, device_type, device_location,
                       transaction_ip_address_location, transaction_frequency,
                       is_anomaly, confirmed_legit
                FROM transactions
                WHERE user_id = ?
                  AND (is_anomaly = 0 OR confirmed_legit = 1 OR otp_status = 'verified')
                  AND (training_quarantined IS NULL OR training_quarantined = 0)
                ORDER BY {SQL_ORDER_USER_RECENT_FIRST}
                LIMIT ?
                """,
                (user_id, int(limit)),
            ).fetchall()
        finally:
            conn.close()
    out = []
    for r in rows:
        d = {k: r[k] for k in r.keys()}
        d["is_anomaly"] = bool(d.get("is_anomaly"))
        d["confirmed_legit"] = bool(d.get("confirmed_legit"))
        out.append(d)
    return out


def db_legit_transaction_count(user_id: str, db_path, db_lock) -> int:
    if not user_id:
        return 0
    with db_lock:
        conn = get_db_conn(db_path)
        try:
            n = conn.execute(
                """
                SELECT COUNT(*) FROM transactions
                WHERE user_id = ? AND (is_anomaly = 0 OR confirmed_legit = 1)
                """,
                (user_id,),
            ).fetchone()[0]
        finally:
            conn.close()
    return int(n or 0)


def append_transaction_to_legit_csv(txn, fraud_label: int, legit_csv_path, csv_lock):
    """Insert a legit row into legit_transactions.csv and rewrite sorted by user then time."""
    fieldnames = [
        "User_ID", "User_Category", "Transaction_Amount", "Transaction_Channel",
        "Payment_Method", "Timestamp", "Merchant_Category", "Currency",
        "Device_Type", "Device_Location", "Transaction_IP_Address_Location",
        "Transaction_Frequency", "Avg_Transaction_Amount",
        "Avg_Transaction_Frequency", "Deviation_Amount", "Location_Deviation",
        "Device_Change", "Merchant_Change", "Payment_Method_Change", "Is_Weekend", "Is_Night", "Fraud"
    ]

    row = {
        "User_ID": txn.get("User_ID"),
        "User_Category": txn.get("User_Category"),
        "Transaction_Amount": txn.get("Transaction_Amount"),
        "Transaction_Channel": txn.get("Transaction_Channel"),
        "Payment_Method": txn.get("Payment_Method"),
        "Timestamp": txn.get("Timestamp"),
        "Merchant_Category": txn.get("Merchant_Category"),
        "Currency": txn.get("Currency"),
        "Device_Type": txn.get("Device_Type"),
        "Device_Location": txn.get("Device_Location"),
        "Transaction_IP_Address_Location": txn.get("Transaction_IP_Address_Location"),
        "Transaction_Frequency": txn.get("Transaction_Frequency", 0),
        "Avg_Transaction_Amount": txn.get("Avg_Transaction_Amount", 0),
        "Avg_Transaction_Frequency": txn.get("Avg_Transaction_Frequency", 0),
        "Deviation_Amount": txn.get("Deviation_Amount", 0),
        "Location_Deviation": txn.get("Location_Deviation", 0),
        "Device_Change": txn.get("Device_Change", 0),
        "Merchant_Change": txn.get("Merchant_Change", 0),
        "Payment_Method_Change": txn.get("Payment_Method_Change", 0),
        "Is_Weekend": txn.get("Is_Weekend", 0),
        "Is_Night": txn.get("Is_Night", 0),
        "Fraud": int(fraud_label),
    }
    new_row = {k: row.get(k) for k in fieldnames}

    with csv_lock:
        if os.path.exists(legit_csv_path):
            try:
                with open(legit_csv_path, "r", newline="") as rf:
                    reader = csv.reader(rf)
                    existing_header = next(reader, None)
                if existing_header != fieldnames:
                    raise ValueError(
                        "legit_transactions.csv header does not match expected schema. "
                        "Regenerate the dataset/training artifacts (dataset.py + train.py) or delete the old legit_transactions.csv."
                    )
            except Exception:
                raise
            df = pd.read_csv(legit_csv_path)
            if list(df.columns) != fieldnames:
                raise ValueError(
                    "legit_transactions.csv columns do not match expected schema. "
                    "Regenerate the dataset/training artifacts (dataset.py + train.py) or fix the CSV header."
                )
        else:
            df = pd.DataFrame(columns=fieldnames)

        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        uid_num = df["User_ID"].astype(str).str.extract(r"(\d+)", expand=False)
        df["_sort_uid"] = pd.to_numeric(uid_num, errors="coerce")
        df["_sort_uid"] = df["_sort_uid"].fillna(-1)
        df["_sort_ts"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df = df.sort_values(by=["_sort_uid", "User_ID", "_sort_ts"], ascending=[True, True, True])
        df = df.drop(columns=["_sort_uid", "_sort_ts"])
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
        df = df[fieldnames]
        df.to_csv(legit_csv_path, index=False)
