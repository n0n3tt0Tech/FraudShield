import argparse
import csv
import json
import os
import pprint
import random
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pyotp
import tensorflow as tf
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from tensorflow.keras import layers, models

import api_features
import api_storage

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------- CONFIG -----------------------
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
LEGIT_CSV_PATH = os.path.join(PROJECT_ROOT, "legit_transactions.csv")
PREPROCESSOR_PATH = os.path.join(PROJECT_ROOT, "preprocessor.pkl")
AUTOENCODER_PATH = os.path.join(PROJECT_ROOT, "fraud_autoencoder_model.keras")
USER_THRESHOLDS_PATH = os.path.join(PROJECT_ROOT, "user_thresholds.json")
CATEGORY_THRESHOLDS_PATH = os.path.join(PROJECT_ROOT, "category_thresholds.json")
LOG_PATH = os.path.join(PROJECT_ROOT, "transaction_logs.json")
DB_PATH = os.path.join(PROJECT_ROOT, "transactions.db")

ADAPTIVE_PERCENTILE = 95
TOP_FEATURES_COUNT = 10

MIN_USER_TXNS_FOR_PERSONAL_THRESHOLD = 100
RETRAIN_EVERY_N_LEGIT_TXNS = 5
RETRAIN_STATE_PATH = os.path.join(PROJECT_ROOT, "retrain_state.json")
RETRAIN_MIN_INTERVAL_DAYS = 7
RETRAIN_SCHEDULER_POLL_SECONDS = 60
XAI_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "xai_images")

GMAIL_ADDRESS = os.environ.get("GMAIL_ADDRESS", "")
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "")
OTP_EXPIRY_SECONDS = 60
PENDING_OTP_TTL_SECONDS = 600

RETRAIN_SEED = 42
RETRAIN_REFIT_PREPROCESSOR = False
RETRAIN_FINE_TUNE_EPOCHS = 5
RETRAIN_FULL_EPOCHS = 25
RETRAIN_BATCH_SIZE = 256

# ----------------------- THREADING -----------------------
PREDICTION_POOL = ThreadPoolExecutor(max_workers=4)
THRESHOLD_LOCK = threading.Lock()
CSV_LOCK = threading.Lock()
DB_LOCK = threading.Lock()

RETRAIN_LOCK = threading.Lock()
RETRAIN_POOL = ThreadPoolExecutor(max_workers=1)
RETRAIN_FUTURE = None

USER_LEGIT_STATS_LOCK = threading.Lock()
USER_LEGIT_STATS = {}

PENDING_OTP_LOCK = threading.Lock()
PENDING_OTPS: dict[str, dict] = {}

QUARANTINE_LOG_PATH = os.path.join(PROJECT_ROOT, "quarantine_log.csv")

# ----------------------- UTILS -----------------------

def load_preprocessor(path=PREPROCESSOR_PATH):
    """Load the fitted sklearn preprocessing pipeline from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Preprocessor not found at {path}")
    return joblib.load(path)

def load_autoencoder(path=AUTOENCODER_PATH):
    """Load the trained Keras autoencoder model from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Autoencoder not found at {path}")
    return models.load_model(path)

def load_user_thresholds(path=USER_THRESHOLDS_PATH):
    """Load per-user anomaly thresholds from JSON (user_id -> threshold)."""
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)

def save_user_thresholds(thresholds, path=USER_THRESHOLDS_PATH):
    """Persist per-user thresholds to JSON."""
    with open(path, "w") as f:
        json.dump(thresholds, f, indent=4)

def load_category_thresholds(path=CATEGORY_THRESHOLDS_PATH):
    """Load per-category anomaly thresholds from JSON (category -> threshold)."""
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)

def save_category_thresholds(thresholds, path=CATEGORY_THRESHOLDS_PATH):
    """Persist per-category thresholds to JSON."""
    with open(path, "w") as f:
        json.dump(thresholds, f, indent=4)

def load_user_category_map(path=LEGIT_CSV_PATH):
    """Build a mapping of user_id -> user_category from the legit CSV (if available)."""
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path, usecols=["User_ID", "User_Category"]).drop_duplicates()
        return df.set_index("User_ID")["User_Category"].to_dict()
    except Exception:
        return {}

def _load_user_legit_stats(path=LEGIT_CSV_PATH):
    """Load cached per-user running stats (avg_amount, avg_frequency, count) from legit CSV."""
    stats = {}
    if not os.path.exists(path):
        return stats

    try:
        with open(path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                uid = row.get("User_ID")
                if not uid:
                    continue
                try:
                    avg_amt = float(row.get("Avg_Transaction_Amount") or 0)
                except Exception:
                    avg_amt = 0
                try:
                    avg_freq = float(row.get("Avg_Transaction_Frequency") or 1.0)
                except Exception:
                    avg_freq = 1.0
                prev = stats.get(uid)
                if prev is None:
                    stats[uid] = {"avg_amount": avg_amt, "avg_frequency": avg_freq, "count": 1}
                else:
                    prev["avg_amount"] = avg_amt
                    prev["avg_frequency"] = avg_freq
                    prev["count"] += 1
    except Exception:
        return stats
    return stats


def _append_quarantine_row(
    transaction_id: str,
    user_id: str,
    reconstruction_error: float | None,
    user_threshold: float | None,
    reason: str,
    ts: str | None,
    path: str = QUARANTINE_LOG_PATH,
):
    fieldnames = [
        "transaction_id",
        "user_id",
        "reconstruction_error",
        "user_threshold",
        "timestamp",
        "reason",
    ]
    row = {
        "transaction_id": str(transaction_id or "").strip(),
        "user_id": str(user_id or "").strip(),
        "reconstruction_error": reconstruction_error,
        "user_threshold": user_threshold,
        "timestamp": ts or datetime.now(timezone.utc).isoformat(),
        "reason": str(reason or "").strip(),
    }
    with CSV_LOCK:
        exists = os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                w.writeheader()
            w.writerow(row)

def _get_user_legit_stats(user_id: str):
    """Return cached per-user stats: (avg_amount, avg_frequency, count).

    Falls back to (0.0, 1.0, 0) when user is unknown.
    """
    if not user_id:
        return 0.0, 1.0, 0
    with USER_LEGIT_STATS_LOCK:
        if not USER_LEGIT_STATS:
            USER_LEGIT_STATS.update(_load_user_legit_stats())
        s = USER_LEGIT_STATS.get(user_id)
        if not s:
            return 0.0, 1.0, 0
        return float(s.get("avg_amount", 0.0)), float(s.get("avg_frequency", 1.0)), int(s.get("count", 0))


def _load_retrain_state(path=RETRAIN_STATE_PATH):
    """Load retraining state (legit_since_retrain, last_retrain_at) from JSON."""
    if not os.path.exists(path):
        return {
            "legit_since_retrain": 0,
            "last_retrain_at": None,
            "last_legit_row_count": 0,
            "retrain_window_user_ids": [],
            "next_retrain_at": None,
        }
    try:
        with open(path, "r") as f:
            state = json.load(f)
        if not isinstance(state, dict):
            return {
                "legit_since_retrain": 0,
                "last_retrain_at": None,
                "last_legit_row_count": 0,
                "retrain_window_user_ids": [],
                "next_retrain_at": None,
            }
        if "legit_since_retrain" not in state:
            state["legit_since_retrain"] = 0
        if "last_retrain_at" not in state:
            state["last_retrain_at"] = None
        if "last_legit_row_count" not in state:
            state["last_legit_row_count"] = 0
        if "retrain_window_user_ids" not in state or not isinstance(
            state.get("retrain_window_user_ids"), list
        ):
            state["retrain_window_user_ids"] = []
        if "next_retrain_at" not in state:
            state["next_retrain_at"] = None
        return state
    except Exception:
        return {
            "legit_since_retrain": 0,
            "last_retrain_at": None,
            "last_legit_row_count": 0,
            "retrain_window_user_ids": [],
            "next_retrain_at": None,
        }

def _save_retrain_state(state, path=RETRAIN_STATE_PATH):
    """Persist retraining state to JSON (best-effort)."""
    try:
        with open(path, "w") as f:
            json.dump(state, f, indent=4)
    except Exception:
        return False
    return True


def _parse_iso_dt(value: str | None) -> datetime | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        dt = pd.to_datetime(raw, errors="coerce", utc=True)
    except Exception:
        return None
    try:
        if pd.isna(dt):
            return None
    except Exception:
        pass
    try:
        return dt.to_pydatetime()
    except Exception:
        return None


def _should_retrain_now(state: dict, now: datetime) -> bool:
    scheduled = _parse_iso_dt(state.get("next_retrain_at"))
    if scheduled is not None and now >= scheduled:
        return True

    last = _parse_iso_dt(state.get("last_retrain_at"))
    if last is None:
        return False
    try:
        age_days = (now - last).total_seconds() / (24 * 3600)
    except Exception:
        return False
    return age_days >= float(RETRAIN_MIN_INTERVAL_DAYS)


def _xai_safe_filename(user_id: str, ts: str | None) -> str:
    uid = (user_id or "unknown").strip() or "unknown"
    dt = _parse_iso_dt(ts)
    if dt is None:
        dt = datetime.now(timezone.utc)
    stamp = dt.astimezone(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    return f"{uid}_{stamp}.png"


def _save_xai_image(user_id: str, timestamp: str | None, top_features: list) -> str | None:
    """Save an XAI bar chart showing % contribution per top feature.

    ``top_features`` is expected as: [[feature_name, error_contribution], ...]
    """
    if not user_id or not top_features:
        return None

    items = []
    for x in top_features:
        try:
            if not isinstance(x, (list, tuple)) or len(x) != 2:
                continue
            name = str(x[0])
            val = float(x[1])
            if not name:
                continue
            if name.startswith("User_ID") or name == "DayOfMonth":
                continue
            items.append((name, val))
        except Exception:
            continue
    if not items:
        return None

    total = sum(v for _, v in items)
    if total <= 0:
        return None

    names = [n for n, _ in items][::-1]
    pct = [100.0 * (v / total) for _, v in items][::-1]

    try:
        os.makedirs(XAI_OUTPUT_DIR, exist_ok=True)
    except Exception:
        return None

    fname = _xai_safe_filename(user_id, timestamp)
    out_path = os.path.join(XAI_OUTPUT_DIR, fname)

    try:
        fig_h = max(2.8, 0.4 * len(names) + 1.2)
        fig, ax = plt.subplots(figsize=(10.5, fig_h), dpi=150)
        bars = ax.barh(names, pct, color="#4F46E5", alpha=0.9)
        ax.set_xlabel("Contribution (%)")
        ax.set_xlim(0, max(5.0, max(pct) * 1.15))
        ax.set_title("Top Feature Contributions")
        ax.grid(axis="x", linestyle="--", alpha=0.25)
        for b, p in zip(bars, pct):
            ax.text(b.get_width() + 0.2, b.get_y() + b.get_height() / 2, f"{p:.1f}%", va="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
    except Exception:
        try:
            plt.close("all")
        except Exception:
            pass
        return None

    return out_path


def _send_otp_email(to_email: str, otp_code: str, amount: float | None, transaction_id: str) -> None:
    if not to_email or "@" not in str(to_email):
        raise ValueError("Invalid email")
    if not GMAIL_ADDRESS or not GMAIL_APP_PASSWORD:
        raise RuntimeError("Missing Gmail SMTP credentials. Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD env vars.")

    msg = MIMEMultipart("alternative")
    msg["Subject"] = "FraudSafe OTP Verification"
    msg["From"] = GMAIL_ADDRESS
    msg["To"] = to_email

    amt_str = f"{float(amount):,.2f}" if isinstance(amount, (int, float)) else "N/A"
    html = f"""
    <html>
      <body style=\"font-family: Arial, sans-serif;\">
        <h2>OTP Verification Required</h2>
        <p>We detected unusual activity for a transaction.</p>
        <p><b>Transaction ID:</b> {transaction_id}</p>
        <p><b>Amount:</b> {amt_str} PKR</p>
        <p>Your OTP is:</p>
        <div style=\"font-size: 28px; font-weight: 800; letter-spacing: 4px; margin: 12px 0;\">{otp_code}</div>
        <p>This OTP is valid for <b>{OTP_EXPIRY_SECONDS} seconds</b>.</p>
        <p>If you did not initiate this, you can ignore this email.</p>
      </body>
    </html>
    """
    msg.attach(MIMEText(html, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_ADDRESS, [to_email], msg.as_string())


def _generate_and_store_otp(transaction_id: str, txn_payload: dict, user_email: str, log_entry: dict | None = None) -> str:
    secret = pyotp.random_base32()
    totp = pyotp.TOTP(secret, digits=6, interval=OTP_EXPIRY_SECONDS)
    code = totp.now()
    now = time.time()
    expires_at = now + float(OTP_EXPIRY_SECONDS)
    purge_at = now + float(PENDING_OTP_TTL_SECONDS)
    with PENDING_OTP_LOCK:
        PENDING_OTPS[str(transaction_id)] = {
            "secret": secret,
            "expires_at": expires_at,
            "purge_at": purge_at,
            "txn_payload": txn_payload,
            "email": user_email,
            "log_entry": log_entry,
        }
    return code


def _pop_pending_otp(transaction_id: str) -> dict | None:
    with PENDING_OTP_LOCK:
        return PENDING_OTPS.pop(str(transaction_id), None)


def _get_pending_otp(transaction_id: str) -> dict | None:
    with PENDING_OTP_LOCK:
        return PENDING_OTPS.get(str(transaction_id))


def _cleanup_expired_pending_otps() -> None:
    now = time.time()
    with PENDING_OTP_LOCK:
        expired = [
            tid
            for tid, v in PENDING_OTPS.items()
            if float(v.get("purge_at") or v.get("expires_at") or 0) < now
        ]
        for tid in expired:
            PENDING_OTPS.pop(tid, None)


def _compute_xai_top_features_filtered(X, recon, feature_names: list[str], cat_cols: list[str], top_n: int):
    """Compute top features with filtering so charts stay interpretable.

    For one-hot groups, we only keep the *active* category for:
    - Transaction_Channel
    - User_Category
    """
    try:
        x0 = np.asarray(X)[0]
        r0 = np.asarray(recon)[0]
    except Exception:
        return api_features.compute_top_features(X, recon, feature_names, top_n=top_n)

    errs = np.square(x0 - r0)

    allowed = set(range(len(feature_names)))

    # For each one-hot group, keep only the active category feature.
    # This avoids confusing charts like showing multiple labels for the same field.
    for col in (cat_cols or []):
        if not isinstance(col, str):
            continue
        if col == "User_ID":
            continue
        prefix = f"{col}_"
        idx = [i for i, n in enumerate(feature_names) if isinstance(n, str) and n.startswith(prefix)]
        if not idx:
            continue
        try:
            active_i = max(idx, key=lambda i: float(x0[i]))
        except Exception:
            continue
        for i in idx:
            if i != active_i:
                allowed.discard(i)

    scored = []
    for i, name in enumerate(feature_names):
        if i not in allowed:
            continue
        if isinstance(name, str) and (name.startswith("User_ID") or name == "DayOfMonth"):
            continue
        try:
            scored.append((name, float(errs[i])))
        except Exception:
            continue

    scored.sort(key=lambda t: t[1], reverse=True)
    return [[n, v] for n, v in scored[: int(top_n)]]


def _compute_user_threshold_from_legit_csv(user_id: str):
    """Compute a per-user threshold (percentile of reconstruction errors) from legit history."""
    if not user_id or not os.path.exists(LEGIT_CSV_PATH):
        return None
    try:
        df = pd.read_csv(LEGIT_CSV_PATH)
    except Exception:
        return None
    if "Fraud" in df.columns:
        df = df[df["Fraud"] == 0]
    if "User_ID" not in df.columns:
        return None
    df_user = df[df["User_ID"] == user_id].copy()
    if len(df_user) < MIN_USER_TXNS_FOR_PERSONAL_THRESHOLD:
        return None

    df_user = api_features.prepare_df_for_model(df_user)
    if len(df_user) == 0:
        return None
    try:
        with THRESHOLD_LOCK:
            preprocessor = PREPROCESSOR
            autoencoder = AUTOENCODER
        X_user = preprocessor.transform(df_user).astype("float32")
        recon_user = autoencoder.predict(X_user, verbose=0)
        errors = np.mean(np.square(X_user - recon_user), axis=1)
        return float(np.percentile(errors, ADAPTIVE_PERCENTILE))
    except Exception:
        return None

def _maybe_create_user_threshold(user_id: str):
    """Create and persist a per-user threshold once the user has enough legit history."""
    if not user_id:
        return
    if user_id in USER_THRESHOLDS:
        return
    _, _, count = _get_user_legit_stats(user_id)
    if int(count) < MIN_USER_TXNS_FOR_PERSONAL_THRESHOLD:
        return
    thr = _compute_user_threshold_from_legit_csv(user_id)
    if thr is None:
        return
    with THRESHOLD_LOCK:
        if user_id in USER_THRESHOLDS:
            return
        USER_THRESHOLDS[user_id] = float(thr)
        save_user_thresholds(USER_THRESHOLDS)

def _recompute_feature_names(preprocessor):
    """Recompute flattened feature names from the ColumnTransformer (OHE + numeric)."""
    cat_cols = preprocessor.transformers_[0][2]
    num_cols = preprocessor.transformers_[1][2]
    ohe = preprocessor.transformers_[0][1]
    cat_names = ohe.get_feature_names_out(cat_cols)
    return list(cat_names) + list(num_cols)

def _retrain_global_model(users_to_refresh_user_thresholds=None):
    """Retrain the global autoencoder and refresh thresholds from legit_transactions.csv.

    Runs in a background thread; updates global PREPROCESSOR/AUTOENCODER and threshold JSONs.
    Per-user thresholds in JSON are updated only for ``users_to_refresh_user_thresholds``
    (the users who contributed legit rows in the retrain window); others are unchanged.
    Category thresholds are updated only for ``User_Category`` values seen for those users
    in the CSV; other categories are unchanged.
    """
    global PREPROCESSOR, AUTOENCODER, USER_THRESHOLDS, CATEGORY_THRESHOLDS, USER_CATEGORY_MAP, FEATURE_NAMES, USER_LEGIT_STATS

    if not os.path.exists(LEGIT_CSV_PATH):
        return False
    try:
        df = pd.read_csv(LEGIT_CSV_PATH)
    except Exception:
        return False
    if "Fraud" in df.columns:
        df = df[df["Fraud"] == 0].copy()
    if len(df) == 0:
        return False

    print(
        "\n=== [retrain] Background autoencoder retraining started "
        f"(user threshold refresh for: {users_to_refresh_user_thresholds or []}) ===\n",
        flush=True,
    )

    os.environ["PYTHONHASHSEED"] = str(RETRAIN_SEED)
    random.seed(RETRAIN_SEED)
    np.random.seed(RETRAIN_SEED)
    try:
        tf.random.set_seed(RETRAIN_SEED)
    except Exception:
        pass

    df_legit = api_features.prepare_df_for_model(df)

    state = _load_retrain_state()
    try:
        last_count = int(state.get("last_legit_row_count") or 0)
    except Exception:
        last_count = 0

    if last_count == 0 and state.get("last_retrain_at") is not None:
        last_count = int(len(df_legit))
        state["last_legit_row_count"] = last_count
        _save_retrain_state(state)

    try:
        new_rows_df = df_legit.iloc[last_count:].copy()
    except Exception:
        new_rows_df = df_legit.copy()

    if len(new_rows_df) == 0:
        state["legit_since_retrain"] = 0
        state["last_retrain_at"] = datetime.now(timezone.utc).isoformat()
        state["last_legit_row_count"] = int(len(df_legit))
        _save_retrain_state(state)
        return True

    with THRESHOLD_LOCK:
        preprocessor_current = PREPROCESSOR
        autoencoder_current = AUTOENCODER
        user_category_map_current = dict(USER_CATEGORY_MAP)
        user_thresholds_base = dict(USER_THRESHOLDS)
        category_thresholds_base = dict(CATEGORY_THRESHOLDS)

    preprocessor = preprocessor_current
    if RETRAIN_REFIT_PREPROCESSOR:
        cat_cols = [
            "User_ID","User_Category","Transaction_Channel","Payment_Method",
            "Merchant_Category","Currency","Device_Type","Device_Location",
            "Transaction_IP_Address_Location"
        ]
        num_cols = [col for col in df_legit.columns if col not in cat_cols]
        preprocessor = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", MinMaxScaler(), num_cols)
        ])
        _ = preprocessor.fit_transform(df_legit)
        joblib.dump(preprocessor, PREPROCESSOR_PATH)

    X_new = preprocessor.transform(new_rows_df).astype("float32")
    input_dim = int(X_new.shape[1])

    autoencoder = autoencoder_current
    can_fine_tune = False
    try:
        model_in_dim = int(autoencoder.input_shape[-1])
        can_fine_tune = model_in_dim == input_dim
    except Exception:
        can_fine_tune = False

    if not can_fine_tune:
        autoencoder = models.Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(16, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(input_dim, activation="linear"),
        ])
        autoencoder.compile(optimizer="adam", loss="mse")
        X_full = preprocessor.transform(df_legit).astype("float32")
        autoencoder.fit(
            X_full, X_full,
            epochs=RETRAIN_FULL_EPOCHS,
            batch_size=RETRAIN_BATCH_SIZE,
            validation_split=0.1,
            shuffle=True,
            verbose=1,
        )
    else:
        if last_count == 0:
            try:
                autoencoder.compile(optimizer="adam", loss="mse")
            except Exception:
                pass
            X_full = preprocessor.transform(df_legit).astype("float32")
            autoencoder.fit(
                X_full, X_full,
                epochs=RETRAIN_FULL_EPOCHS,
                batch_size=RETRAIN_BATCH_SIZE,
                validation_split=0.1,
                shuffle=True,
                verbose=1,
            )
        else:
            try:
                autoencoder.compile(optimizer="adam", loss="mse")
            except Exception:
                pass
            autoencoder.fit(
                X_new, X_new,
                epochs=RETRAIN_FINE_TUNE_EPOCHS,
                batch_size=RETRAIN_BATCH_SIZE,
                validation_split=0.0,
                shuffle=True,
                verbose=1,
            )

    autoencoder.save(AUTOENCODER_PATH)

    user_category_map = user_category_map_current
    if "User_ID" in df.columns and "User_Category" in df.columns:
        user_category_map = (
            df[["User_ID", "User_Category"]]
            .drop_duplicates()
            .set_index("User_ID")["User_Category"]
            .to_dict()
        )

    # Per-user / per-category JSON thresholds: only refresh users (and their categories)
    # who had a legit append in this retrain window; others keep existing values.
    user_thresholds = dict(user_thresholds_base)
    category_thresholds = dict(category_thresholds_base)

    X_imp = preprocessor.transform(df_legit).astype("float32")
    recon_imp = autoencoder.predict(X_imp, verbose=0)
    errors_all = np.mean(np.square(X_imp - recon_imp), axis=1)

    refresh_uids = []
    seen_r = set()
    for u in users_to_refresh_user_thresholds or []:
        su = str(u).strip() if u is not None else ""
        if su and su not in seen_r:
            seen_r.add(su)
            refresh_uids.append(su)

    if "User_ID" in df_legit.columns and refresh_uids:
        for uid in refresh_uids:
            try:
                mask = (df_legit["User_ID"].astype(str) == uid).to_numpy()
            except Exception:
                continue
            user_errors = errors_all[mask]
            if user_errors.size == 0:
                user_thresholds.pop(uid, None)
                continue
            if int(user_errors.size) < MIN_USER_TXNS_FOR_PERSONAL_THRESHOLD:
                user_thresholds.pop(uid, None)
                continue
            user_thresholds[uid] = float(np.percentile(user_errors, ADAPTIVE_PERCENTILE))

    categories_to_refresh = set()
    if "User_ID" in df.columns and "User_Category" in df.columns and refresh_uids:
        for uid in refresh_uids:
            try:
                sub = df.loc[df["User_ID"].astype(str) == uid, "User_Category"].dropna()
            except Exception:
                continue
            for c in sub.astype(str).unique():
                categories_to_refresh.add(str(c))

    if "User_Category" in df_legit.columns and categories_to_refresh:
        for category in categories_to_refresh:
            try:
                mask = (df_legit["User_Category"].astype(str) == category).to_numpy()
            except Exception:
                continue
            cat_errors = errors_all[mask]
            if cat_errors.size == 0:
                continue
            category_thresholds[str(category)] = float(np.percentile(cat_errors, ADAPTIVE_PERCENTILE))

    with THRESHOLD_LOCK:
        if RETRAIN_REFIT_PREPROCESSOR:
            PREPROCESSOR = load_preprocessor()
        AUTOENCODER = load_autoencoder()
        USER_THRESHOLDS = user_thresholds
        CATEGORY_THRESHOLDS = category_thresholds
        USER_CATEGORY_MAP = load_user_category_map()
        FEATURE_NAMES = _recompute_feature_names(PREPROCESSOR)

    api_features.configure_training_safety(AUTOENCODER, USER_THRESHOLDS)
    with USER_LEGIT_STATS_LOCK:
        USER_LEGIT_STATS = {}
    save_user_thresholds(USER_THRESHOLDS)
    save_category_thresholds(CATEGORY_THRESHOLDS)

    state = _load_retrain_state()
    state["legit_since_retrain"] = 0
    state["last_retrain_at"] = datetime.now(timezone.utc).isoformat()
    state["last_legit_row_count"] = int(len(df_legit))
    _save_retrain_state(state)
    print("=== [retrain] Finished; model and thresholds saved ===\n", flush=True)
    return True

def _schedule_retrain_if_needed(user_id=None):
    """Schedule background retraining when time-based conditions are met."""
    global RETRAIN_FUTURE
    state = _load_retrain_state()
    uids_list = state.get("retrain_window_user_ids")
    if not isinstance(uids_list, list):
        uids_list = []
    if user_id:
        uids_list.append(str(user_id))
    state["retrain_window_user_ids"] = uids_list
    now = datetime.now(timezone.utc)
    if not _should_retrain_now(state, now):
        _save_retrain_state(state)
        return False

    snap = []
    seen = set()
    for u in uids_list:
        su = str(u).strip() if u is not None else ""
        if su and su not in seen:
            seen.add(su)
            snap.append(su)

    with RETRAIN_LOCK:
        if RETRAIN_FUTURE is not None and not RETRAIN_FUTURE.done():
            return False
        state = _load_retrain_state()
        state["legit_since_retrain"] = 0
        state["retrain_window_user_ids"] = []
        state["next_retrain_at"] = None
        _save_retrain_state(state)
        RETRAIN_FUTURE = RETRAIN_POOL.submit(_retrain_global_model, snap)
        return True


def _retrain_scheduler_loop():
    """Background loop: triggers retrain when scheduled/weekly conditions are met."""
    while True:
        try:
            now = datetime.now(timezone.utc)
            state = _load_retrain_state()
            if _should_retrain_now(state, now):
                _schedule_retrain_if_needed(None)
        except Exception:
            pass
        time.sleep(float(RETRAIN_SCHEDULER_POLL_SECONDS))

def _apply_history_features(txn):
    """Compute behavioral change flags (payment/merchant/device) using the user's recent logs."""
    user_id = txn.get("User_ID")
    payment_method = txn.get("Payment_Method")
    merchant_category = txn.get("Merchant_Category")
    device_type = txn.get("Device_Type")
    if not user_id:
        return

    def _norm(v):
        if v is None:
            return ""
        return str(v).strip().lower()

    prev_methods = api_storage.get_last_n_user_values_from_logs(user_id, "payment_method", DB_PATH, DB_LOCK, 10)
    prev_merchants = api_storage.get_last_n_user_values_from_logs(user_id, "merchant_category", DB_PATH, DB_LOCK, 10)
    prev_devices = api_storage.get_last_n_user_values_from_logs(user_id, "device_type", DB_PATH, DB_LOCK, 10)

    if payment_method:
        pm = _norm(payment_method)
        pm_hist = {_norm(x) for x in (prev_methods or []) if _norm(x)}
        txn["Payment_Method_Change"] = 0 if (len(pm_hist) == 0 or pm in pm_hist) else 1

    if merchant_category:
        mc = _norm(merchant_category)
        mc_hist = {_norm(x) for x in (prev_merchants or []) if _norm(x)}
        txn["Merchant_Change"] = 0 if (len(mc_hist) == 0 or mc in mc_hist) else 1

    if device_type:
        dt = _norm(device_type)
        dt_hist = {_norm(x) for x in (prev_devices or []) if _norm(x)}
        txn["Device_Change"] = 0 if (len(dt_hist) == 0 or dt in dt_hist) else 1

def _build_feature_debug(txn, computed_meta, user_id):
    """Structured view of DB context and computed features (for verbose API responses)."""
    prior = api_storage.get_prior_db_transactions_for_user(user_id, DB_PATH, DB_LOCK, 10)
    prev_pm = api_storage.get_last_n_user_values_from_logs(user_id, "payment_method", DB_PATH, DB_LOCK, 10)
    prev_mc = api_storage.get_last_n_user_values_from_logs(user_id, "merchant_category", DB_PATH, DB_LOCK, 10)
    prev_dt = api_storage.get_last_n_user_values_from_logs(user_id, "device_type", DB_PATH, DB_LOCK, 10)
    prev_loc = api_storage.get_last_n_user_values_from_logs(user_id, "device_location", DB_PATH, DB_LOCK, 10)
    n_db_legit = api_storage.db_legit_transaction_count(user_id, DB_PATH, DB_LOCK)
    return {
        "note": (
            "Change flags compare the current txn to the last 10 stored values per field in SQLite "
            "(newest first). Location deviation uses last 10 device_location values when IP/city pair is incomplete."
        ),
        "db_legit_transaction_count_before_request": n_db_legit,
        "prior_transactions_from_db_newest_first": prior,
        "history_values_used_for_change_flags": {
            "payment_method": prev_pm,
            "merchant_category": prev_mc,
            "device_type": prev_dt,
            "device_location": prev_loc,
        },
        "current_transaction_for_model": {
            "User_ID": txn.get("User_ID"),
            "User_Category": txn.get("User_Category"),
            "Transaction_Amount": txn.get("Transaction_Amount"),
            "Transaction_Channel": txn.get("Transaction_Channel"),
            "Payment_Method": txn.get("Payment_Method"),
            "Timestamp": str(txn.get("Timestamp")) if txn.get("Timestamp") is not None else None,
            "Merchant_Category": txn.get("Merchant_Category"),
            "Currency": txn.get("Currency"),
            "Device_Type": txn.get("Device_Type"),
            "Device_Location": txn.get("Device_Location"),
            "Transaction_IP_Address_Location": txn.get("Transaction_IP_Address_Location"),
            "Transaction_Frequency": txn.get("Transaction_Frequency"),
            "Is_Weekend": txn.get("Is_Weekend"),
            "Is_Night": txn.get("Is_Night"),
        },
        "computed_features": {
            "Avg_Transaction_Amount": txn.get("Avg_Transaction_Amount"),
            "Avg_Transaction_Frequency": txn.get("Avg_Transaction_Frequency"),
            "Deviation_Amount": txn.get("Deviation_Amount"),
            "Location_Deviation": txn.get("Location_Deviation"),
            "Payment_Method_Change": txn.get("Payment_Method_Change"),
            "Merchant_Change": txn.get("Merchant_Change"),
            "Device_Change": txn.get("Device_Change"),
            "avg_amount_prior_from_history": computed_meta.get("avg_amount_prior") if computed_meta else None,
            "avg_frequency_prior_from_history": computed_meta.get("avg_freq_prior") if computed_meta else None,
            "avg_amount_expanding_including_current": txn.get("Avg_Transaction_Amount"),
            "avg_frequency_expanding_including_current": txn.get("Avg_Transaction_Frequency"),
            "avg_amount_used_for_logs": computed_meta.get("avg_amount_used") if computed_meta else None,
            "avg_frequency_used_for_logs": computed_meta.get("avg_frequency_used") if computed_meta else None,
            "rolling_next_avg_amount_if_saved_legit": computed_meta.get("avg_amount_next") if computed_meta else None,
            "rolling_next_avg_frequency_if_saved_legit": computed_meta.get("avg_frequency_next") if computed_meta else None,
            "legit_count_after_rolling_update_if_saved": computed_meta.get("legit_count_next") if computed_meta else None,
        },
    }

# -------------------- LOAD MODELS & THRESHOLDS --------------------
api_storage.init_db(DB_PATH, DB_LOCK, seed_csv_path=LEGIT_CSV_PATH)
PREPROCESSOR = load_preprocessor()
AUTOENCODER = load_autoencoder()
CATEGORY_THRESHOLDS = load_category_thresholds()
USER_CATEGORY_MAP = load_user_category_map()
# NOTE: Per-user thresholds are no longer used for inference threshold selection.
# We keep category-level thresholds only.
USER_THRESHOLDS = {}
api_features.configure_training_safety(AUTOENCODER, USER_THRESHOLDS)

cat_cols = PREPROCESSOR.transformers_[0][2]
num_cols = PREPROCESSOR.transformers_[1][2]
ohe = PREPROCESSOR.transformers_[0][1]
cat_names = ohe.get_feature_names_out(cat_cols)
FEATURE_NAMES = list(cat_names) + list(num_cols)

# -------------------- FLASK APP --------------------
app = Flask(__name__)
CORS(app)

threading.Thread(target=_retrain_scheduler_loop, daemon=True).start()

# Storefront constraints (demo guardrails)
MIN_AMOUNT_PKR = 1000.0

def _compute_category_threshold(category: str):
    """Compute a category threshold as median of existing per-user thresholds in that category."""
    values = [
        float(thr)
        for uid, thr in USER_THRESHOLDS.items()
        if USER_CATEGORY_MAP.get(uid) == category
    ]
    if not values:
        return None
    return float(np.median(values))

def get_threshold_for_txn(txn):
    """Select the threshold for a transaction using category thresholds only."""
    # Simplified logic (per-user thresholds intentionally removed):
    # 1) Use txn.User_Category if present
    # 2) Else infer category from USER_CATEGORY_MAP using user_id
    # 3) Else default
    user_id = txn.get("User_ID")

    category = txn.get("User_Category")
    if not category and user_id:
        category = USER_CATEGORY_MAP.get(user_id)

    # Keep the in-memory mapping warm if the client provides category.
    if user_id and category:
        USER_CATEGORY_MAP[user_id] = category

    if category and category in CATEGORY_THRESHOLDS:
        return float(CATEGORY_THRESHOLDS[category]), "category"

    return 0.02, "default"

def _compute_user_stats_from_logs(user_id: str):
    """Compatibility wrapper for fetching per-user legit stats."""
    if not user_id:
        return 0.0, 1.0, 0
    with DB_LOCK:
        conn = api_storage.get_db_conn(DB_PATH)
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS c,
                    AVG(COALESCE(amount, 0)) AS avg_amount,
                    AVG(COALESCE(transaction_frequency, 1)) AS avg_freq
                FROM transactions
                WHERE user_id = ? AND (is_anomaly = 0 OR confirmed_legit = 1)
                """,
                (user_id,),
            ).fetchone()
        finally:
            conn.close()
    if row and int(row["c"] or 0) > 0:
        return float(row["avg_amount"] or 0.0), float(row["avg_freq"] or 1.0), int(row["c"] or 0)
    return _get_user_legit_stats(user_id)

def _compute_transaction_frequency_for_same_day(user_id: str, dt: datetime) -> float:
    """Return same-user same-day frequency as (count so far on date + 1)."""
    if not user_id:
        return 1.0
    day_prefix = dt.strftime("%Y-%m-%d")
    with DB_LOCK:
        conn = api_storage.get_db_conn(DB_PATH)
        try:
            row = conn.execute(
                """
                SELECT COUNT(*) AS c
                FROM transactions
                WHERE user_id = ? AND timestamp LIKE ?
                  AND (is_anomaly = 0 OR confirmed_legit = 1 OR otp_status = 'verified')
                """,
                (str(user_id), f"{day_prefix}%"),
            ).fetchone()
        finally:
            conn.close()
    c = int(row["c"] or 0) if row else 0
    return float(c + 1)

def _compute_location_deviation(current_location: str, user_id: str):
    """Compute location deviation based on user's previous locations"""
    prev_locations = api_storage.get_last_n_user_values_from_logs(user_id, "device_location", DB_PATH, DB_LOCK, 10)
    if not prev_locations:
        return 0
    return 0 if current_location in prev_locations else 1

def _compute_automatic_features(txn):
    """Compute features automatically from minimal input"""
    user_id = txn.get("User_ID")
    current_amount = float(txn.get("Transaction_Amount", 0) or 0)
    device_location = txn.get("Device_Location", "")
    txn_location = txn.get("Transaction_IP_Address_Location", "")
    current_frequency = float(txn.get("Transaction_Frequency", 1) or 1)

    # Prior legit history only (DB first, else CSV cache).
    avg_amount_prior, avg_freq_prior, prev_count = _compute_user_stats_from_logs(user_id)
    pc = int(prev_count or 0)
    avg_amount_prior = float(avg_amount_prior or 0.0)
    avg_freq_prior = float(avg_freq_prior or 1.0)

    # Match training (dataset.py): expanding mean INCLUDING the current row, then
    # Deviation_Amount = abs(amount - expanding_mean).
    if pc == 0:
        avg_amt_incl = current_amount
        avg_freq_incl = current_frequency
    else:
        denom = pc + 1
        avg_amt_incl = (avg_amount_prior * pc + current_amount) / denom
        avg_freq_incl = (avg_freq_prior * pc + current_frequency) / denom

    deviation_amount = abs(current_amount - avg_amt_incl)

    # Compute location deviation
    dl = str(device_location or "").strip().lower()
    tl = str(txn_location or "").strip().lower()
    if dl and tl:
        location_deviation = 0 if dl == tl else 1
    else:
        location_deviation = _compute_location_deviation(device_location, user_id)

    # Set computed features
    txn["Avg_Transaction_Amount"] = avg_amt_incl
    txn["Avg_Transaction_Frequency"] = avg_freq_incl
    txn["Deviation_Amount"] = deviation_amount
    txn["Location_Deviation"] = location_deviation

    # Set default values for features that will be computed by history
    if "Payment_Method_Change" not in txn:
        txn["Payment_Method_Change"] = 0
    if "Merchant_Change" not in txn:
        txn["Merchant_Change"] = 0
    if "Device_Change" not in txn:
        txn["Device_Change"] = 0

    denom_next = pc + 1
    return {
        "legit_count_next": denom_next,
        # Prior-only means (history before this txn); used for logging / dashboards.
        "avg_amount_used": avg_amount_prior if pc > 0 else current_amount,
        "avg_frequency_used": avg_freq_prior if pc > 0 else current_frequency,
        "avg_amount_prior": avg_amount_prior,
        "avg_freq_prior": avg_freq_prior,
        # Same values as txn fields (expanding mean including current).
        "avg_amount_next": avg_amt_incl,
        "avg_frequency_next": avg_freq_incl,
    }

def threaded_predict(txn, threshold, preprocessor, autoencoder):
    """Run model inference for a single transaction and return (X, recon, error)."""
    X, _ = api_features.preprocess_single(txn, preprocessor)
    recon = autoencoder.predict(X, verbose=0)
    error = float(np.mean(np.square(X - recon)))
    return X, recon, error


def _row_to_txn_for_preprocess(row: dict, user_category: str | None) -> dict:
    ts = row.get("timestamp")
    dt = pd.to_datetime(ts, errors="coerce")
    if pd.isna(dt):
        dt = datetime.now()
    txn = {
        "User_ID": row.get("user_id"),
        "User_Category": user_category or "Unknown",
        "Transaction_Amount": row.get("amount"),
        "Transaction_Channel": row.get("transaction_channel") or "Online",
        "Payment_Method": row.get("payment_method") or "Unknown",
        "Timestamp": str(ts) if ts is not None else dt.isoformat(sep=" "),
        "Merchant_Category": row.get("merchant_category") or "Unknown",
        "Currency": "PKR",
        "Device_Type": row.get("device_type") or "Unknown",
        "Device_Location": row.get("device_location") or "Unknown",
        "Transaction_IP_Address_Location": row.get("transaction_ip_address_location") or "Unknown",
        "Transaction_Frequency": row.get("transaction_frequency") or 1.0,
        "Avg_Transaction_Amount": row.get("avg_transaction_amount_used") or 0.0,
        "Avg_Transaction_Frequency": row.get("avg_transaction_frequency_used") or 1.0,
        "Deviation_Amount": 0.0,
        "Location_Deviation": 0,
        "Device_Change": 0,
        "Merchant_Change": 0,
        "Payment_Method_Change": 0,
        "Is_Weekend": 1 if int(dt.weekday()) >= 5 else 0,
        "Is_Night": 1 if int(dt.hour) <= 4 else 0,
    }
    return txn


@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint: score a transaction, optionally confirm legit to adapt thresholds."""
    global PREPROCESSOR, AUTOENCODER, USER_THRESHOLDS, CATEGORY_THRESHOLDS, USER_CATEGORY_MAP

    data = request.get_json()
    if not data or 'transaction' not in data:
        return jsonify({"error": "Invalid JSON, provide 'transaction' key"}), 400

    txn = api_features.normalize_txn_defaults(data['transaction'], _compute_transaction_frequency_for_same_day)
    confirm = data.get('confirm', False)
    verbose = str(request.args.get("verbose", "")).strip().lower() in ("1", "true", "yes")
    if not verbose:
        v = data.get("verbose")
        verbose = v is True or (isinstance(v, (int, float)) and v == 1) or str(v or "").strip().lower() in ("1", "true", "yes")

    # Compute automatic features from minimal input
    computed_meta = _compute_automatic_features(txn)
    
    # Apply history features (payment method, merchant, device changes)
    _apply_history_features(txn)

    feature_debug = None
    if verbose and txn.get("User_ID"):
        feature_debug = _build_feature_debug(txn, computed_meta, txn.get("User_ID"))
    
    # Print computed features to terminal (extra detail when verbose=1)
    print("\n=== Computed Features ===")
    print(f"User_ID: {txn.get('User_ID')}")
    print(f"Avg_Transaction_Amount: {txn.get('Avg_Transaction_Amount', 0):.2f}")
    print(f"Avg_Transaction_Frequency: {txn.get('Avg_Transaction_Frequency', 0):.2f}")
    if computed_meta:
        print(f"Avg_Transaction_Amount_Next: {float(computed_meta.get('avg_amount_next', 0)):.2f}")
        print(f"Avg_Transaction_Frequency_Next: {float(computed_meta.get('avg_frequency_next', 0)):.2f}")
    print(f"Deviation_Amount: {txn.get('Deviation_Amount', 0):.2f}")
    print(f"Location_Deviation: {txn.get('Location_Deviation', 0)}")
    print(f"Payment_Method_Change: {txn.get('Payment_Method_Change', 0)}")
    print(f"Merchant_Change: {txn.get('Merchant_Change', 0)}")
    print(f"Device_Change: {txn.get('Device_Change', 0)}")
    print(f"Timestamp: {txn.get('Timestamp')}")
    print(f"Transaction_Amount: {float(txn.get('Transaction_Amount', 0) or 0):.2f}")
    print(f"Currency: {txn.get('Currency')}")
    print(f"Transaction_Frequency: {txn.get('Transaction_Frequency')}")
    print(f"Is_Weekend: {txn.get('Is_Weekend')}")
    print(f"Is_Night: {txn.get('Is_Night')}")
    print(f"User_Category: {txn.get('User_Category')}")
    print(f"Transaction_Channel: {txn.get('Transaction_Channel')}")
    print(f"Payment_Method: {txn.get('Payment_Method')}")
    print(f"Merchant_Category: {txn.get('Merchant_Category')}")
    print(f"Device_Type: {txn.get('Device_Type')}")
    print(f"Device_Location: {txn.get('Device_Location')}")
    print(f"Transaction_IP_Address_Location: {txn.get('Transaction_IP_Address_Location')}")
    if verbose and feature_debug:
        print("\n--- feature_debug (DB context + computed) ---")
        pprint.pprint(feature_debug, width=120, compact=False)
    print("========================\n")

    user_id = txn.get("User_ID")
    threshold, threshold_source = get_threshold_for_txn(txn)

    effective_threshold = float(threshold)

    try:
        preprocessor = PREPROCESSOR
        autoencoder = AUTOENCODER
        future = PREDICTION_POOL.submit(threaded_predict, txn, effective_threshold, preprocessor, autoencoder)
        X, recon, error = future.result()
    except Exception as e:
        return jsonify({"error": f"Prediction error: {e}"}), 500

    is_anomaly = bool(error > float(effective_threshold))

    result = {
        "is_anomaly": bool(is_anomaly),
        "reconstruction_error": error,
        "threshold_used": effective_threshold,
        "threshold_source": threshold_source
    }

    # Rule-based: device location vs IP location mismatch (all users; not applied when confirm=True).
    if (not confirm) and api_features.device_and_ip_location_mismatch(txn):
        is_anomaly = True
        result["is_anomaly"] = True
        result["fraud_rule_applied"] = True
        result["fraud_rule"] = "device_ip_location_mismatch"

    if user_id and confirm and is_anomaly:
        with THRESHOLD_LOCK:
            current_threshold = USER_THRESHOLDS.get(user_id, threshold)
            new_threshold = max(current_threshold, error)
            USER_THRESHOLDS[user_id] = new_threshold
            save_user_thresholds(USER_THRESHOLDS)

            category = txn.get("User_Category") or USER_CATEGORY_MAP.get(user_id)
            if category:
                USER_CATEGORY_MAP[user_id] = category
                computed = _compute_category_threshold(category)
                if computed is not None:
                    CATEGORY_THRESHOLDS[category] = computed
                    save_category_thresholds(CATEGORY_THRESHOLDS)
        result['threshold_updated'] = True
        result['new_threshold'] = new_threshold

    top_features = []
    if is_anomaly and not confirm:
        try:
            top_features = _compute_xai_top_features_filtered(
                X,
                recon,
                FEATURE_NAMES,
                cat_cols,
                TOP_FEATURES_COUNT,
            )
            result['top_features'] = top_features
            xai_path = _save_xai_image(user_id, txn.get("Timestamp"), top_features)
            if xai_path:
                result["xai_image"] = os.path.basename(xai_path)
        except Exception as e:
            result['xai_error'] = str(e)

    # Persist minimal transaction fields for dashboard visibility
    # When OTP gating is enabled, we need a stable transaction_id that the client can verify.
    tx_id = (data.get("_transaction_id") or str(uuid.uuid4())).strip()
    log_entry = {
        "transaction_id": tx_id,
        "user_id": user_id,
        "amount": txn.get("Transaction_Amount"),
        "timestamp": txn.get("Timestamp") or datetime.now(timezone.utc).isoformat(),
        "transaction_channel": txn.get("Transaction_Channel"),
        "payment_method": txn.get("Payment_Method"),
        "merchant_category": txn.get("Merchant_Category"),
        "device_type": txn.get("Device_Type"),
        "device_location": txn.get("Device_Location"),
        "transaction_ip_address_location": txn.get("Transaction_IP_Address_Location"),
        "transaction_frequency": txn.get("Transaction_Frequency"),
        "avg_transaction_amount_used": computed_meta.get("avg_amount_used") if computed_meta else None,
        "avg_transaction_frequency_used": computed_meta.get("avg_frequency_used") if computed_meta else None,
        "avg_transaction_amount_next": computed_meta.get("avg_amount_next") if computed_meta else None,
        "avg_transaction_frequency_next": computed_meta.get("avg_frequency_next") if computed_meta else None,
        "legit_count_next": computed_meta.get("legit_count_next") if computed_meta else None,
        "reconstruction_error": error,
        "threshold": effective_threshold,
        "is_anomaly": bool(is_anomaly),
        "confirmed_legit": bool(confirm),
        "top_features": top_features or result.get("top_features", []),
        "otp_status": None,
        "otp_error": None,
        "training_quarantined": False,
    }

    # OTP gate: if flagged fraud, require OTP instead of finalizing immediately.
    if is_anomaly and not confirm:
        _cleanup_expired_pending_otps()
        raw_user_email = data.get("user_email")
        raw_email = data.get("email")
        user_email = (raw_user_email or raw_email or txn.get("Email") or "").strip()
        if not user_email:
            user_email = str(GMAIL_ADDRESS or "").strip()
        if not user_email:
            # No email available: fallback to normal fraud logging
            log_entry["otp_status"] = "blocked"
            keys = sorted([str(k) for k in (data or {}).keys()])
            diag = f"missing_email; keys={keys}; email={raw_email!r}; user_email={raw_user_email!r}"
            log_entry["otp_error"] = diag
            result["otp_error"] = diag
            api_storage.save_log(log_entry, DB_PATH, DB_LOCK, LOG_PATH)
            return jsonify(result)

        try:
            otp_code = _generate_and_store_otp(tx_id, data.get("transaction") or {}, user_email, log_entry=log_entry)
            _send_otp_email(user_email, otp_code, txn.get("Transaction_Amount"), tx_id)
        except Exception as e:
            log_entry["otp_status"] = "blocked"
            log_entry["otp_error"] = str(e)
            api_storage.save_log(log_entry, DB_PATH, DB_LOCK, LOG_PATH)
            result["otp_error"] = str(e)
            return jsonify(result)

        log_entry["otp_status"] = "pending"
        api_storage.save_log(log_entry, DB_PATH, DB_LOCK, LOG_PATH)
        otp_triggers = []
        if is_anomaly:
            otp_triggers.append("anomaly_score")
        if result.get("fraud_rule") == "device_ip_location_mismatch":
            otp_triggers.append("device_ip_location_mismatch")

        body = {
            "status": "otp_required",
            "transaction_id": tx_id,
            "is_anomaly": bool(is_anomaly),
            "reconstruction_error": float(error),
            "threshold_used": float(effective_threshold),
            "threshold_source": threshold_source,
            "otp_triggers": otp_triggers,
        }
        return jsonify(body)

    api_storage.save_log(log_entry, DB_PATH, DB_LOCK, LOG_PATH)

    # Only append to legit_transactions.csv if the transaction is confirmed as legitimate
    if not is_anomaly or confirm:
        fraud_label = 0  # Always 0 since we're only saving legit transactions
        try:
            if computed_meta:
                txn["Avg_Transaction_Amount"] = float(computed_meta.get("avg_amount_next", txn.get("Avg_Transaction_Amount", 0)))
                txn["Avg_Transaction_Frequency"] = float(computed_meta.get("avg_frequency_next", txn.get("Avg_Transaction_Frequency", 0)))
            api_storage.append_transaction_to_legit_csv(txn, fraud_label, LEGIT_CSV_PATH, CSV_LOCK)
            if user_id and computed_meta:
                with USER_LEGIT_STATS_LOCK:
                    USER_LEGIT_STATS[user_id] = {
                        "avg_amount": float(computed_meta.get("avg_amount_next", 0.0)),
                        "avg_frequency": float(computed_meta.get("avg_frequency_next", 1.0)),
                        "count": int(computed_meta.get("legit_count_next", 0)),
                    }
            if user_id:
                _maybe_create_user_threshold(user_id)
            if _schedule_retrain_if_needed(user_id):
                result["retrain_scheduled"] = True
        except Exception as e:
            result["csv_append_error"] = str(e)

    if verbose and feature_debug is not None:
        result["feature_debug"] = feature_debug

    return jsonify(result)

@app.route('/transaction', methods=['POST'])
def transaction():
    """Compatibility endpoint: accepts flat transaction payload and returns prediction."""
    from card_auth import (
        authenticate_card,
        get_card_salt,
        hash_pan,
        is_card_new,
        log_auth_failure,
        mark_card_used,
        normalize_pan,
    )

    payload = request.get_json()
    if not payload:
        return jsonify({"error": "Invalid JSON payload"}), 400

    card_layer_meta = None
    inferred_user_id = None
    if api_features.payload_has_full_card_fields(payload):
        try:
            em = int(payload["expiry_month"])
            ey = int(payload["expiry_year"])
        except (TypeError, ValueError):
            return jsonify({"error": "expiry_month and expiry_year must be integers"}), 400

        auth = authenticate_card(
            payload["card_number"],
            payload["cardholder_name"],
            em,
            ey,
            payload["cvv"],
            db_path=DB_PATH,
        )
        if not auth.get("authenticated"):
            pan_h = hash_pan(get_card_salt(), normalize_pan(str(payload.get("card_number") or "")))
            log_auth_failure(pan_h, auth.get("code", "AUTH_FAIL"), DB_PATH)
            return jsonify({
                "status": "declined",
                "stage": "card_authentication",
                "reason": auth.get("reason"),
                "code": auth.get("code"),
                "is_anomaly": None,
                "reconstruction_error": None,
            }), 401

        inferred_user_id = auth.get("user_id")
        card_layer_meta = {
            "card_id": auth["card_id"],
            "card_type": auth["card_type"],
            "is_new_card": is_card_new(auth["card_id"], DB_PATH),
        }

        # Trust DB, not user-supplied identifiers.
        if inferred_user_id:
            payload["user_id"] = str(inferred_user_id)
        if not payload.get("user_category") and inferred_user_id:
            payload["user_category"] = USER_CATEGORY_MAP.get(str(inferred_user_id))

    txn = api_features.map_transaction_request(payload, _compute_transaction_frequency_for_same_day)
    if not txn.get("User_ID"):
        return jsonify({"error": "Missing required field: user_id"}), 400
    if txn.get("Transaction_Amount") is None:
        return jsonify({"error": "Missing required field: amount"}), 400
    try:
        txn["Transaction_Amount"] = float(txn["Transaction_Amount"])
    except Exception:
        return jsonify({"error": "Invalid amount; must be numeric"}), 400

    # Basic server-side guardrails for the storefront demo
    try:
        amount = float(txn.get("Transaction_Amount") or 0)
    except Exception:
        amount = 0.0
    if amount < MIN_AMOUNT_PKR:
        return jsonify({"error": f"Amount must be at least {int(MIN_AMOUNT_PKR)} PKR"}), 400
    if str(txn.get("Currency") or "PKR").strip().upper() != "PKR":
        return jsonify({"error": "Currency must be PKR"}), 400

    # Require core categorical fields for the trained preprocessor.
    required_cat = {
        "Transaction_Channel": "transaction_channel",
        "Payment_Method": "payment_method",
        "Merchant_Category": "merchant_category",
        "Device_Type": "device_type",
        "Device_Location": "device_location",
        "Transaction_IP_Address_Location": "ip_location",
        "User_Category": "user_category",
    }
    missing = [api_name for k, api_name in required_cat.items() if not str(txn.get(k) or "").strip()]
    if missing:
        return jsonify({"error": f"Missing required field(s): {', '.join(missing)}"}), 400

    if card_layer_meta is not None:
        txn["is_new_card"] = int(card_layer_meta["is_new_card"])
        txn["card_type"] = card_layer_meta["card_type"]

    wrapped = {"transaction": txn, "_transaction_id": str(uuid.uuid4())}
    if "confirm" in payload:
        wrapped["confirm"] = bool(payload.get("confirm"))
    if payload.get("verbose") is not None:
        wrapped["verbose"] = payload.get("verbose")

    if payload.get("email") is not None:
        wrapped["email"] = payload.get("email")
    if payload.get("user_email") is not None:
        wrapped["user_email"] = payload.get("user_email")

    with app.test_request_context("/predict", method="POST", json=wrapped):
        resp = predict()

    if isinstance(resp, tuple):
        rvp, status = resp[0], resp[1]
    else:
        rvp, status = resp, (resp.status_code or 200)
    body = rvp.get_json(silent=True)
    if body is None:
        body = {}

    if status == 200 and card_layer_meta is not None:
        body["card_id"] = card_layer_meta["card_id"]
        body["card_type"] = card_layer_meta["card_type"]
        body["is_new_card"] = card_layer_meta["is_new_card"]
        if inferred_user_id:
            body["user_id"] = str(inferred_user_id)
            body["user_category"] = payload.get("user_category")
        mark_card_used(card_layer_meta["card_id"], DB_PATH)

    return jsonify(body), status


@app.route("/verify-otp", methods=["POST"])
def verify_otp():
    payload = request.get_json(silent=True) or {}
    tx_id = str(payload.get("transaction_id") or "").strip()
    otp = str(payload.get("otp") or "").strip()
    if not tx_id or not otp:
        return jsonify({"status": "failed", "message": "transaction_id and otp are required."}), 400

    _cleanup_expired_pending_otps()
    pending = _get_pending_otp(tx_id)
    if not pending:
        return jsonify({"status": "failed", "message": "Invalid or expired OTP."}), 400

    try:
        expires_at = float(pending.get("expires_at") or 0)
    except Exception:
        expires_at = 0
    if time.time() > expires_at:
        # Keep pending record so user can resend within PENDING_OTP_TTL_SECONDS.
        return jsonify({"status": "failed", "message": "OTP expired. Please resend OTP."}), 400

    secret = str(pending.get("secret") or "")
    totp = pyotp.TOTP(secret, digits=6, interval=OTP_EXPIRY_SECONDS)
    ok = False
    try:
        # valid_window=1 handles edge cases around the 60s boundary while we still enforce expires_at.
        ok = bool(totp.verify(otp, valid_window=1))
    except Exception:
        ok = False

    if not ok:
        return jsonify({"status": "failed", "message": "Invalid or expired OTP."}), 400

    # Verified: update DB row and clean pending store.
    pending_full = _pop_pending_otp(tx_id) or {}
    base = pending_full.get("log_entry") or {"transaction_id": tx_id}
    base = dict(base)
    base["otp_status"] = "verified"
    base["is_anomaly"] = False
    base["confirmed_legit"] = True
    base["otp_error"] = None
    base["training_quarantined"] = False
    api_storage.save_log(base, DB_PATH, DB_LOCK, LOG_PATH)

    # Treat verified OTP transactions as legit for training/stats.
    quarantined = False
    quarantine_reason = None
    try:
        txn_payload = pending_full.get("txn_payload") or {}
        if isinstance(txn_payload, dict) and txn_payload:
            user_id = str(txn_payload.get("User_ID") or base.get("user_id") or "").strip()
            if user_id:
                txn_norm = api_features.normalize_txn_defaults(txn_payload, _compute_transaction_frequency_for_same_day)
                computed_meta = _compute_automatic_features(txn_norm)
                _apply_history_features(txn_norm)
                try:
                    with THRESHOLD_LOCK:
                        preprocessor = PREPROCESSOR
                    Xv, _ = api_features.preprocess_single(txn_norm, preprocessor)
                    safe, details = api_features.is_safe_for_training(Xv, user_id)
                except Exception:
                    safe, details = True, {"reason": "training_safety_check_failed"}

                if safe:
                    api_storage.append_transaction_to_legit_csv(txn_norm, 0, LEGIT_CSV_PATH, CSV_LOCK)
                else:
                    quarantined = True
                    if isinstance(details, dict):
                        quarantine_reason = details.get("reason")

                    base["training_quarantined"] = True
                    try:
                        api_storage.save_log(base, DB_PATH, DB_LOCK, LOG_PATH)
                    except Exception:
                        pass
                    _append_quarantine_row(
                        transaction_id=tx_id,
                        user_id=user_id,
                        reconstruction_error=details.get("reconstruction_error") if isinstance(details, dict) else None,
                        user_threshold=details.get("user_threshold") if isinstance(details, dict) else None,
                        reason=(details.get("reason") if isinstance(details, dict) else "quarantined"),
                        ts=txn_norm.get("Timestamp"),
                    )

                if computed_meta:
                    with USER_LEGIT_STATS_LOCK:
                        USER_LEGIT_STATS[user_id] = {
                            "avg_amount": float(computed_meta.get("avg_amount_next", 0.0)),
                            "avg_frequency": float(computed_meta.get("avg_frequency_next", 1.0)),
                            "count": int(computed_meta.get("legit_count_next", 0)),
                        }
                if safe:
                    _maybe_create_user_threshold(user_id)
                    _schedule_retrain_if_needed(user_id)
    except Exception:
        pass
    body = {"status": "approved", "message": "Transaction verified."}
    if quarantined:
        body["training_quarantined"] = True
        if quarantine_reason:
            body["training_quarantine_reason"] = str(quarantine_reason)
    return jsonify(body)


@app.route("/resend-otp", methods=["POST"])
def resend_otp():
    payload = request.get_json(silent=True) or {}
    tx_id = str(payload.get("transaction_id") or "").strip()
    if not tx_id:
        return jsonify({"error": "transaction_id is required"}), 400
    _cleanup_expired_pending_otps()
    pending = _get_pending_otp(tx_id)
    if not pending:
        return jsonify({"error": "No pending OTP for this transaction_id"}), 404

    try:
        purge_at = float(pending.get("purge_at") or 0)
    except Exception:
        purge_at = 0
    if purge_at and time.time() > purge_at:
        _pop_pending_otp(tx_id)
        return jsonify({"error": "OTP session expired. Please re-submit the transaction."}), 404

    user_email = str(pending.get("email") or "").strip()
    txn_payload = pending.get("txn_payload") or {}
    log_entry = pending.get("log_entry")
    amount = None
    try:
        amount = float(txn_payload.get("Transaction_Amount"))
    except Exception:
        try:
            amount = float(txn_payload.get("amount"))
        except Exception:
            amount = None
    try:
        otp_code = _generate_and_store_otp(tx_id, txn_payload, user_email, log_entry=log_entry)
        _send_otp_email(user_email, otp_code, amount, tx_id)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"status": "resent"})

@app.route("/stats", methods=["GET"])
def stats():
    """API endpoint: return dashboard aggregate counts (total/fraud/legit)."""
    logs = api_storage.load_logs(DB_PATH, DB_LOCK, LOG_PATH)
    total = len(logs)
    fraud = sum(1 for l in logs if l["is_anomaly"])
    legit = total - fraud
    return jsonify({
        "total": total,
        "fraud": fraud,
        "legit": legit
    })

@app.route("/logs", methods=["GET"])
def logs():
    """API endpoint: transaction logs for the dashboard. Optional ``?user_id=U1`` filters one user (time-ordered)."""
    uid = request.args.get("user_id")
    return jsonify(api_storage.load_logs(DB_PATH, DB_LOCK, LOG_PATH, user_id=uid))

@app.route("/client-context", methods=["GET"])
def client_context():
    """Return best-effort client network context for checkout autofill."""
    forwarded_for = request.headers.get("X-Forwarded-For", "")
    candidate_ip = forwarded_for.split(",")[0].strip() if forwarded_for else ""
    remote_ip = request.remote_addr or ""
    ip_address = candidate_ip or remote_ip or "unknown"

    # In local development, geo headers are usually absent; frontend can override.
    city = (
        request.headers.get("X-Geo-City")
        or request.headers.get("CF-IPCity")
        or ""
    )
    country = (
        request.headers.get("X-Geo-Country")
        or request.headers.get("CF-IPCountry")
        or ""
    )
    parts = [p.strip() for p in [city, country] if p and str(p).strip()]
    ip_location = ", ".join(parts) if parts else "Unknown"

    return jsonify({
        "ip_address": ip_address,
        "ip_location": ip_location,
        "geo_source": "proxy_headers",
    })


@app.route("/retrain-schedule", methods=["GET", "POST"])
def retrain_schedule():
    state = _load_retrain_state()
    if request.method == "GET":
        return jsonify({
            "last_retrain_at": state.get("last_retrain_at"),
            "next_retrain_at": state.get("next_retrain_at"),
            "min_interval_days": RETRAIN_MIN_INTERVAL_DAYS,
        })

    payload = request.get_json(silent=True) or {}
    v = payload.get("next_retrain_at")
    if v is None or str(v).strip() == "":
        state["next_retrain_at"] = None
    else:
        dt = _parse_iso_dt(str(v))
        if dt is None:
            return jsonify({"error": "Invalid next_retrain_at. Use ISO format e.g. 2026-05-06T12:00:00Z"}), 400
        state["next_retrain_at"] = dt.isoformat()
    _save_retrain_state(state)
    return jsonify({
        "last_retrain_at": state.get("last_retrain_at"),
        "next_retrain_at": state.get("next_retrain_at"),
    })

# -------------------- CLI --------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()

    print(f"Starting Flask server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)

