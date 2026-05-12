import pandas as pd
import numpy as np
import joblib
import json
from tensorflow.keras import layers, models
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score
import os

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("legit_transactions.csv")

# Only legitimate transactions
df_legit = df[df["Fraud"] == 0].copy()
df_legit.drop("Fraud", axis=1, inplace=True)

# Keep a copy of the full legit population.
# We will train on representative users only, but compute category thresholds on this
# broader population so thresholds reflect real category behavior beyond the 4 users.
df_legit_all = df_legit.copy()

# -----------------------------
# 2. Training set selection
# -----------------------------
# Updated behavior:
# - Train on ALL legitimate transactions (all users) instead of sampling representative users.

df_legit["Timestamp"] = pd.to_datetime(df_legit["Timestamp"], errors="coerce")
df_legit["Hour"] = df_legit["Timestamp"].dt.hour
df_legit["DayOfWeek"] = df_legit["Timestamp"].dt.weekday

# Train on the full legit dataset.
df_legit = df_legit.copy()

# -----------------------------
# 3. Timestamp to numeric (for model input)
# -----------------------------
df_legit["DayOfMonth"] = df_legit["Timestamp"].dt.day
df_legit.drop("Timestamp", axis=1, inplace=True)

# Prepare the full legit population with the same timestamp-derived features.
df_legit_all["Timestamp"] = pd.to_datetime(df_legit_all["Timestamp"], errors="coerce")
df_legit_all["Hour"] = df_legit_all["Timestamp"].dt.hour
df_legit_all["DayOfWeek"] = df_legit_all["Timestamp"].dt.weekday
df_legit_all["DayOfMonth"] = df_legit_all["Timestamp"].dt.day
df_legit_all.drop("Timestamp", axis=1, inplace=True)

# -----------------------------
# 3. Columns
# -----------------------------
cat_cols = [
    "User_ID","User_Category","Transaction_Channel","Payment_Method",
    "Merchant_Category","Currency","Device_Type","Device_Location",
    "Transaction_IP_Address_Location"
]
num_cols = [col for col in df_legit.columns if col not in cat_cols]
print("Numerical columns:", num_cols)

# -----------------------------
# 4. Preprocessor
# -----------------------------
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", MinMaxScaler(), num_cols)
])

X_train = preprocessor.fit_transform(df_legit)
X_train = X_train.astype("float32")
joblib.dump(preprocessor, "preprocessor.pkl")

# -----------------------------
# 5. Autoencoder
# -----------------------------
input_dim = X_train.shape[1]
autoencoder = models.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(input_dim, activation="linear")
])

autoencoder.compile(optimizer="adam", loss="mse")
autoencoder.fit(
    X_train, X_train,
    epochs=25,
    batch_size=256,
    validation_split=0.1,
    shuffle=True
)

autoencoder.save("fraud_autoencoder_model.keras")

# -----------------------------
# 6. Compute per-category thresholds ONLY
# -----------------------------
# We no longer persist per-user thresholds to disk.
#
# IMPORTANT:
# - The autoencoder is trained on ALL legitimate transactions.
# - Category thresholds are computed on ALL legitimate transactions.

X_all = preprocessor.transform(df_legit_all).astype("float32")
recon_all = autoencoder.predict(X_all, verbose=0)
all_errors = np.mean(np.square(X_all - recon_all), axis=1)

errors_df = pd.DataFrame(
    {
        "User_ID": df_legit_all["User_ID"].values,
        "User_Category": df_legit_all["User_Category"].values,
        "reconstruction_error": all_errors,
    }
)

user_thresholds = {}
for user_id, g in errors_df.groupby("User_ID"):
    errs = g["reconstruction_error"].to_numpy(dtype=float)
    if len(errs) == 0:
        continue
    user_thresholds[str(user_id)] = float(np.percentile(errs, 95))

category_thresholds = {}
for category, g in errors_df.groupby("User_Category"):
    users_in_cat = g["User_ID"].dropna().astype(str).unique().tolist()
    values = [user_thresholds.get(uid) for uid in users_in_cat]
    values = [v for v in values if v is not None]
    if values:
        category_thresholds[str(category)] = float(np.median(values))

with open("category_thresholds.json", "w") as f:
    json.dump(category_thresholds, f, indent=4)

print("Per-category thresholds saved successfully!")

# =====================================================
# 8. PERFORMANCE EVALUATION (UNSUPERVISED)
# =====================================================

print("\n--- Unsupervised Evaluation ---")

print("Reconstruction Error Statistics:")
print("Mean Error :", all_errors.mean())
print("Std Error  :", all_errors.std())
print("95th %ile  :", np.percentile(all_errors, 95))
print("99th %ile  :", np.percentile(all_errors, 99))

threshold_global = np.percentile(all_errors, 95)
false_alert_rate = np.mean(all_errors > threshold_global)

print("False Alert Rate on Legit Data:", round(false_alert_rate * 100, 2), "%")

# # =====================================================
# # 9. OPTIONAL SUPERVISED EVALUATION (IF LABELED FILE EXISTS)
# # =====================================================

# if os.path.exists("test_transactions.csv"):
#     print("\n--- Supervised Evaluation (Labeled Test Data) ---")

#     df_test = pd.read_csv("test_transactions.csv")
#     y_true = df_test["Fraud"].values

#     df_test_proc = df_test.drop("Fraud", axis=1)
#     df_test_proc['Timestamp'] = pd.to_datetime(df_test_proc['Timestamp'])
#     df_test_proc['Hour'] = df_test_proc['Timestamp'].dt.hour
#     df_test_proc['DayOfWeek'] = df_test_proc['Timestamp'].dt.weekday
#     df_test_proc['DayOfMonth'] = df_test_proc['Timestamp'].dt.day
#     df_test_proc.drop("Timestamp", axis=1, inplace=True)

#     X_test = preprocessor.transform(df_test_proc).astype("float32")

#     recon_test = autoencoder.predict(X_test, verbose=0)
#     test_errors = np.mean(np.square(X_test - recon_test), axis=1)

#     y_pred = (test_errors > threshold_global).astype(int)

#     print(classification_report(y_true, y_pred))
#     print("ROC-AUC Score:", roc_auc_score(y_true, test_errors))

# else:
#     print("\nNo labeled test file found. Supervised evaluation skipped.")
