import io, os, joblib, pandas as pd, streamlit as st
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detector")

@st.cache_resource
def load():
    if not os.path.exists("fraud_model.joblib"):
        return None
    # Pickle/joblib models are tied to the library versions used during training.
    # A version mismatch can fail while sklearn reconstructs a decision tree.
    return joblib.load("fraud_model.joblib")

try:
    bundle = load()
except Exception as exc:
    st.error("The saved model could not be loaded. It was likely created with a "
             "different scikit-learn / NumPy version than this app.")
    st.markdown(
        "**Fix:** use the pinned packages in `requirements.txt`, then retrain "
        "the model with `python train_model.py`. Commit the newly generated "
        "`fraud_model.joblib` to the repository and redeploy."
    )
    st.code(f"{type(exc).__name__}: {exc}", language="text")
    st.stop()

if bundle is None:
    st.error("fraud_model.joblib not found. Run `python train_model.py` once "
             "(it downloads the real dataset and trains the model), then commit "
             "the generated model file to the repository.")
    st.stop()

model, FEATURES, m = bundle["model"], bundle["features"], bundle["metrics"]

with st.sidebar:
    st.header("Model")
    st.caption(f"Random Forest · {m['dataset']}")
    st.metric("Precision (test)", m["precision"])
    st.metric("Recall (test)", m["recall"])
    st.metric("F1 (test)", m["f1"])
    st.metric("PR-AUC (test)", m["pr_auc"])
    threshold = st.slider("Fraud threshold", 0.05, 0.95, float(m["threshold"]), 0.01,
        help="Lower = catch more fraud but more false alarms.")

st.write("Upload a CSV with columns **Time, V1–V28, Amount** "
         "(optional **Class** column to score the results).")
up = st.file_uploader("Transactions CSV", type="csv")
if up is None and os.path.exists("sample_transactions_to_upload.csv"):
    if st.button("Use the bundled sample file"):
        st.session_state["use_sample"] = True
    if st.session_state.get("use_sample"):
        up = open("sample_transactions_to_upload.csv", "rb")

if up is not None:
    df = pd.read_csv(up, sep=None, engine="python")   # auto-detects , ; tab delimiters
    # tolerate case/whitespace differences: " v1" / "amount" -> "V1" / "Amount"
    canon = {f.lower(): f for f in FEATURES + ["Class"]}
    df.columns = [canon.get(str(c).strip().lower(), str(c).strip()) for c in df.columns]
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        st.error(f"This file doesn't match the model's input format. "
                 f"{len(missing)} of {len(FEATURES)} required columns are missing.")
        st.write("**Columns found in your file:**", list(df.columns))
        st.info("This model was trained on the ULB dataset, whose inputs are **Time, V1-V28, Amount**. "
                "V1-V28 are anonymised PCA components produced by the original bank, so they cannot be "
                "computed from ordinary fields like merchant, card number or date. Upload a file in the "
                "same format (e.g. `sample_transactions_to_upload.csv`, or rows from Kaggle's "
                "`creditcard.csv`). To score your own column layout, a new model must be trained on "
                "your own labelled data.")
        st.stop()
    proba = model.predict_proba(df[FEATURES])[:, 1]
    out = df.copy()
    out["fraud_probability"] = proba.round(4)
    out["prediction"] = pd.Series(proba >= threshold, index=out.index).map({True: "Fraud", False: "Genuine"})

    n_f = int((out.prediction == "Fraud").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", f"{len(out):,}")
    c2.metric("Flagged fraud", f"{n_f:,}")
    c3.metric("Genuine", f"{len(out) - n_f:,}")

    if "Class" in df.columns:
        y, p = df["Class"], (proba >= threshold).astype(int)
        st.subheader("Model scores on your uploaded file (using the Class labels)")
        a, b, c, d = st.columns(4)
        a.metric("Precision", round(precision_score(y, p, zero_division=0), 3))
        b.metric("Recall", round(recall_score(y, p), 3))
        c.metric("F1", round(f1_score(y, p), 3))
        if y.nunique() == 2:
            d.metric("PR-AUC", round(average_precision_score(y, proba), 3),
                     help="Threshold-independent score of how well fraud is ranked above genuine.")
        else:
            d.metric("PR-AUC", "n/a", help="Needs both fraud and genuine rows in the file.")

    choice = st.radio("Show / download:", ["Fraud only", "Genuine only", "All transactions"],
                      horizontal=True)
    view = out.sort_values("fraud_probability", ascending=False)
    if choice == "Fraud only":
        view = view[view.prediction == "Fraud"]
        fname = "fraud_transactions.csv"
    elif choice == "Genuine only":
        view = view[view.prediction == "Genuine"]
        fname = "genuine_transactions.csv"
    else:
        fname = "all_predictions.csv"

    st.subheader(f"{choice} ({len(view):,} rows)")
    if view.empty:
        st.info("No transactions in this selection at the current threshold.")
    else:
        st.dataframe(view)
        st.download_button(f"⬇️ Download: {choice}", view.to_csv(index=False).encode(),
                           fname, "text/csv")
