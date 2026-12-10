# Credit Card Fraud Detection

## Quick start
Use Python 3.11 (see `runtime.txt`) and install the exact package versions:

    pip install -r requirements.txt
    python train_model.py        # downloads the ULB dataset and creates fraud_model.joblib
    streamlit run app.py

**Important deployment rule:** `fraud_model.joblib` is a serialized scikit-learn
object. It must be created with the same pinned package versions used by the
deployed app. If you already have an older `fraud_model.joblib`, delete it and
re-run `python train_model.py` in this environment. Commit the newly generated
`fraud_model.joblib` to GitHub along with `requirements.txt` and `runtime.txt`.
Do not reuse a model file created under a different scikit-learn version.
If the automatic download fails, get creditcard.csv from
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and put it in data/.

## Web page
Upload a CSV (Time, V1-V28, Amount; optional Class) -> fraud/genuine predictions -> download results.
Use sample_transactions_to_upload.csv (created by training, from held-out test rows) to try it.

## Method
Random Forest, class_weight="balanced_subsample" for imbalance, stratified 60/20/20 split,
decision threshold tuned for F1 on the validation set, metrics reported on the untouched test set
(precision, recall, F1, PR-AUC). Accuracy is deliberately not used.

Note: the dataset is anonymised PCA features from 2013 European card transactions; the model
is a learning project, not a production fraud system. Dataset licence: see Kaggle page.
