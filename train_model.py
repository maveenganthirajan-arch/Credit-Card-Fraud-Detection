"""
Downloads the REAL ULB Credit Card Fraud dataset (if not already in data/),
trains a Random Forest with class weights, evaluates precision/recall/F1,
and saves fraud_model.joblib + metrics.json + a sample CSV for the web app.

Usage:  python train_model.py
Or put your own copy of Kaggle's creditcard.csv into data/creditcard.csv first.
"""
import json, os, sys, urllib.request
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             average_precision_score, confusion_matrix,
                             precision_recall_curve)

DATA = "data/creditcard.csv"
MIRRORS = [  # public mirrors of the original ULB / Kaggle file
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
]
SEED = 42
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

def get_data():
    if os.path.exists(DATA):
        return pd.read_csv(DATA)
    os.makedirs("data", exist_ok=True)
    for url in MIRRORS:
        try:
            print(f"Downloading real dataset from {url} (~150 MB) ...")
            urllib.request.urlretrieve(url, DATA)
            return pd.read_csv(DATA)
        except Exception as e:
            print("  failed:", e)
    sys.exit("Could not download. Download creditcard.csv from "
             "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
             "and place it at data/creditcard.csv, then re-run.")

df = get_data().drop_duplicates()
print(f"{len(df):,} transactions, {int(df.Class.sum())} fraud "
      f"({df.Class.mean():.3%})")

X, y = df[FEATURES], df["Class"]
# 60% train / 20% validation (pick threshold) / 20% test (report)
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

model = RandomForestClassifier(
    n_estimators=150, max_depth=14, min_samples_leaf=3,
    class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
model.fit(X_tr, y_tr)

# F1-optimal threshold chosen on validation data only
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
    train_rows=len(X_tr), test_rows=len(X_te), dataset="ULB Credit Card Fraud (real)")
print(json.dumps(metrics, indent=2))

joblib.dump(dict(model=model, threshold=threshold, features=FEATURES,
                 metrics=metrics), "fraud_model.joblib", compress=3)
json.dump(metrics, open("metrics.json", "w"), indent=2)

# Sample upload file: held-out TEST rows only (never seen in training)
te = pd.concat([X_te, y_te], axis=1)
sample = pd.concat([te[te.Class == 1].sample(min(40, int(y_te.sum())), random_state=SEED),
                    te[te.Class == 0].sample(460, random_state=SEED)]).sample(frac=1, random_state=SEED)
sample.to_csv("sample_transactions_to_upload.csv", index=False)
print("Saved fraud_model.joblib, metrics.json, sample_transactions_to_upload.csv")
