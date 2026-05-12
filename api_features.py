import numpy as np
import pandas as pd
from datetime import datetime


_TRAINING_SAFETY_AUTOENCODER = None
_TRAINING_SAFETY_USER_THRESHOLDS = None


def configure_training_safety(autoencoder, user_thresholds: dict | None) -> None:
    global _TRAINING_SAFETY_AUTOENCODER, _TRAINING_SAFETY_USER_THRESHOLDS
    _TRAINING_SAFETY_AUTOENCODER = autoencoder
    _TRAINING_SAFETY_USER_THRESHOLDS = user_thresholds if isinstance(user_thresholds, dict) else None


def preprocess_single(txn, preprocessor):
    """Convert a single transaction dict into a preprocessed model input array."""
    df = pd.DataFrame([txn])
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df["Hour"] = df["Timestamp"].dt.hour
        df["DayOfWeek"] = df["Timestamp"].dt.weekday
        df["DayOfMonth"] = df["Timestamp"].dt.day
        df.drop("Timestamp", axis=1, inplace=True)
    expected = getattr(preprocessor, "feature_names_in_", None)
    if expected is not None and len(expected) > 0:
        exp = list(expected)
        missing = [c for c in exp if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns required by preprocessor: {missing}")
        df = df[exp]
    X = preprocessor.transform(df).astype("float32")
    return X, df


def compute_top_features(X, recon, feature_names, top_n=10):
    """Return top-N features with highest reconstruction error contribution for a single sample."""
    errors = np.square(X - recon)[0]
    top_idx = np.argsort(errors)[::-1][:top_n]
    return [[feature_names[i], float(errors[i])] for i in top_idx]


def is_safe_for_training(transaction_vector, user_id: str) -> tuple[bool, dict]:
    """Return (is_safe, details) for whether an OTP-verified transaction should be used for retraining.

    Rule: compute reconstruction error using the *current loaded* autoencoder.
    If error > 2.5 * user's current threshold, mark unsafe.
    """
    uid = str(user_id or "").strip()
    model = _TRAINING_SAFETY_AUTOENCODER
    thresholds = _TRAINING_SAFETY_USER_THRESHOLDS

    details = {
        "user_id": uid,
        "reconstruction_error": None,
        "user_threshold": None,
        "reason": None,
    }

    if model is None or thresholds is None:
        details["reason"] = "training_safety_not_configured"
        return True, details

    if not uid:
        details["reason"] = "missing_user_id"
        return False, details

    try:
        thr = float(thresholds.get(uid))
    except Exception:
        thr = None

    details["user_threshold"] = thr
    if thr is None:
        details["reason"] = "missing_user_threshold"
        return True, details

    try:
        X = np.asarray(transaction_vector).astype("float32")
        recon = model.predict(X, verbose=0)
        err = float(np.mean(np.square(X - recon)))
    except Exception:
        details["reason"] = "reconstruction_error_failed"
        return True, details

    details["reconstruction_error"] = err
    if err > 2.5 * float(thr):
        details["reason"] = "poisoning_risk_high_reconstruction_error"
        return False, details
    return True, details


def prepare_df_for_model(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a dataframe for model training/inference by normalizing Timestamp into numeric parts."""
    df = df.copy()
    if "Fraud" in df.columns:
        df.drop("Fraud", axis=1, inplace=True)
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df["Hour"] = df["Timestamp"].dt.hour.fillna(0).astype(int)
        df["DayOfWeek"] = df["Timestamp"].dt.weekday.fillna(0).astype(int)
        df["DayOfMonth"] = df["Timestamp"].dt.day.fillna(1).astype(int)
        df.drop("Timestamp", axis=1, inplace=True)
    return df


def normalize_txn_defaults(txn: dict, frequency_fn) -> dict:
    """Ensure required model features exist for inference."""
    t = dict(txn or {})
    freq_missing = ("Transaction_Frequency" not in t) or (t.get("Transaction_Frequency") in (None, ""))
    if "Currency" not in t:
        t["Currency"] = "PKR"

    ts = t.get("Timestamp")
    dt = pd.to_datetime(ts, errors="coerce")
    if pd.isna(dt):
        dt = datetime.now()
        t["Timestamp"] = dt.isoformat(sep=" ")
    if "Is_Weekend" not in t:
        t["Is_Weekend"] = 1 if dt.weekday() >= 5 else 0
    if "Is_Night" not in t:
        t["Is_Night"] = 1 if int(dt.hour) <= 4 else 0

    try:
        t["Is_Weekend"] = int(float(t["Is_Weekend"]))
    except Exception:
        t["Is_Weekend"] = 1 if dt.weekday() >= 5 else 0
    try:
        t["Is_Night"] = int(float(t["Is_Night"]))
    except Exception:
        t["Is_Night"] = 1 if int(dt.hour) <= 4 else 0

    if freq_missing:
        t["Transaction_Frequency"] = frequency_fn(t.get("User_ID"), dt)
    else:
        try:
            t["Transaction_Frequency"] = float(t["Transaction_Frequency"])
        except Exception:
            t["Transaction_Frequency"] = frequency_fn(t.get("User_ID"), dt)
    return t


def map_transaction_request(payload: dict, frequency_fn) -> dict:
    """Map flat /transaction payload (snake_case) to model transaction schema."""
    mapped = {
        "User_ID": payload.get("user_id"),
        "User_Category": payload.get("user_category"),
        "Transaction_Amount": payload.get("amount"),
        "Transaction_Channel": payload.get("transaction_channel"),
        "Payment_Method": payload.get("payment_method"),
        "Timestamp": payload.get("timestamp"),
        "Merchant_Category": payload.get("merchant_category"),
        "Currency": payload.get("currency"),
        "Device_Type": payload.get("device_type"),
        "Device_Location": payload.get("device_location"),
        "Transaction_IP_Address_Location": payload.get("ip_location"),
        "Transaction_Frequency": None,
    }
    if payload.get("Is_Night") is not None:
        mapped["Is_Night"] = payload.get("Is_Night")
    elif payload.get("is_night") is not None:
        mapped["Is_Night"] = payload.get("is_night")

    if payload.get("Is_Weekend") is not None:
        mapped["Is_Weekend"] = payload.get("Is_Weekend")
    elif payload.get("is_weekend") is not None:
        mapped["Is_Weekend"] = payload.get("is_weekend")

    return normalize_txn_defaults(mapped, frequency_fn)


def payload_has_full_card_fields(payload: dict) -> bool:
    keys = ("card_number", "cardholder_name", "expiry_month", "expiry_year", "cvv")
    if not all(k in payload for k in keys):
        return False
    if payload.get("card_number") is None or not str(payload.get("card_number")).strip():
        return False
    if payload.get("cardholder_name") is None or not str(payload.get("cardholder_name")).strip():
        return False
    if payload.get("expiry_month") is None or payload.get("expiry_year") is None:
        return False
    if payload.get("cvv") is None or not str(payload.get("cvv")).strip():
        return False
    return True


def device_and_ip_location_mismatch(txn) -> bool:
    """True when device city and IP-derived city are both present and differ (rule-based fraud signal)."""
    dl = str(txn.get("Device_Location") or "").strip().lower()
    tl = str(txn.get("Transaction_IP_Address_Location") or "").strip().lower()
    if not dl or not tl:
        return False
    return dl != tl
