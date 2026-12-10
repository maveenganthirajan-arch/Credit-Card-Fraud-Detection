"""
Train the credit-card fraud model using the original ULB/Kaggle dataset.

If data/creditcard.csv is not present, this script downloads it to a temporary
file, validates the complete dataset, and only then renames it into place.
You can also manually place the Kaggle creditcard.csv at data/creditcard.csv.
"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix,
    precision_recall_curve,
)

DATA = os.path.join("data", "creditcard.csv")
TEMP_DATA = DATA + ".download"
MIRRORS = [
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
]
EXPECTED_ROWS = 284_807
REQUIRED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
SEED = 42
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def validate_dataset(path):
    """Reject truncated or wrong CSV files before training."""
    if not os.path.isfile(path):
        raise ValueError("file does not exist")
    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"incomplete dataset: expected {EXPECTED_ROWS:,} rows, found {len(df):,}"
        )
    if df["Class"].isna().any() or not set(df["Class"].unique()).issubset({0, 1}):
        raise ValueError("Class column must contain only 0 and 1")
    return df


def get_data():
    os.makedirs("data", exist_ok=True)

    # Use a local dataset only if it is complete and valid.
    if os.path.exists(DATA):
        try:
            print(f"Validating existing dataset: {DATA}")
            return validate_dataset(DATA)
        except Exception as exc:
            print(f"Existing dataset is incomplete/invalid: {exc}")
            print("Removing the bad file so it cannot be reused.")
            os.remove(DATA)

    # Remove any leftover partial download from an earlier run.
    if os.path.exists(TEMP_DATA):
        os.remove(TEMP_DATA)

    for url in MIRRORS:
        try:
            print(f"Downloading dataset from {url}")
            print("This is about 151 MB; keep the connection active.")
            urllib.request.urlretrieve(url, TEMP_DATA)
            df = validate_dataset(TEMP_DATA)
            os.replace(TEMP_DATA, DATA)
            print(f"Dataset downloaded and validated: {len(df):,} rows.")
            return df
        except Exception as exc:
            print(f"Download/validation failed: {exc}")
            if os.path.exists(TEMP_DATA):
                os.remove(TEMP_DATA)

    sys.exit(
        "\nAutomatic download did not complete.\n"
        "Download creditcard.csv from "
        "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
        "Extract the CSV and place it here:\n"
        "  data/creditcard.csv\n"
        "The complete file must contain 284,807 rows. Then run:\n"
        "  python train_model.py"
    )


df = get_data().drop_duplicates()
print(f"{len(df):,} transactions, {int(df.Class.sum())} fraud "
      f"({df.Class.mean():.3%})")

X, y = df[FEATURES], df["Class"]
X_tr, X_tmp, y_tr, y_tmp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=SEED
)
X_val, X_te, y_val, y_te = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED
)

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=14,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=SEED,
)
model.fit(X_tr, y_tr)

p, r, t = precision_recall_curve(y_val, model.predict_proba(X_val)[:, 1])
f1s = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
threshold = float(t[np.argmax(f1s)])

proba = model.predict_proba(X_te)[:, 1]
pred = (proba >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
metrics = dict(
    threshold=round(threshold, 4),
    precision=round(precision_score(y_te, pred, zero_division=0), 4),
    recall=round(recall_score(y_te, pred), 4),
    f1=round(f1_score(y_te, pred), 4),
    pr_auc=round(average_precision_score(y_te, proba), 4),
    tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    train_rows=len(X_tr), test_rows=len(X_te),
    dataset="ULB Credit Card Fraud (real)",
)
print(json.dumps(metrics, indent=2))

joblib.dump(
    dict(model=model, threshold=threshold, features=FEATURES, metrics=metrics),
    "fraud_model.joblib",
    compress=3,
)
with open("metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

te = pd.concat([X_te, y_te], axis=1)
sample = pd.concat([
    te[te.Class == 1].sample(min(40, int(y_te.sum())), random_state=SEED),
    te[te.Class == 0].sample(460, random_state=SEED),
]).sample(frac=1, random_state=SEED)
sample.to_csv("sample_transactions_to_upload.csv", index=False)
print("Saved fraud_model.joblib, metrics.json, sample_transactions_to_upload.csv")
