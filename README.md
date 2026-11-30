# Credit Card Fraud Detection
WEBSITE:https://credit-card-fraud-detection-gjodszbp8askagaytzzbfd.streamlit.app/

## Quick start
    pip install -r requirements.txt
    python train_model.py        # ONE time: downloads the real ULB dataset, trains, saves fraud_model.joblib
    streamlit run app.py         # opens the web page

After the first training you never need to run train_model.py again.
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
