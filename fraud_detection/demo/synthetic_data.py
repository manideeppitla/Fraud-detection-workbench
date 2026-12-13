"""Generated data for demonstrating the workflow, not a real-world benchmark."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from fraud_detection.evaluation.metrics import find_cost_optimal_threshold
from fraud_detection.features.engineering import FraudPreprocessor

MODEL_VERSION = "xgb-synthetic-demo-v1"
CASE_INPUTS = {
    "routine": {"transaction_amt":27.50,"product_cd":"W","card1":7007,"card2":219,"addr1":140,
                "p_emaildomain":"shop.example","r_emaildomain":"shop.example"},
    "review": {"transaction_amt":930.25,"product_cd":"C","card1":7007,"card2":219,"addr1":140,
               "p_emaildomain":"shop.example","r_emaildomain":"billing.example"},
}

def generate_training_rows(n=4800):
    rng = np.random.default_rng(42)
    dt = 86400 + np.cumsum(rng.integers(10, 240, n))
    card = rng.integers(7000, 7050, n)
    payer = rng.choice(["shop.example","retail.example","market.example"],n)
    receiver = np.where(rng.random(n)<.19,"billing.example",payer)
    product = rng.choice(["W","C","H"],n,p=[.75,.17,.08])
    amount = np.round(np.clip(rng.lognormal(3.8,1.1,n),4,1600),2)
    pattern = ((amount > 310) & (receiver != payer)) | ((amount > 570) & (product == "C"))
    probabilities = np.where(pattern,.92,.008)
    return pd.DataFrame({"TransactionID": np.arange(1,n+1), "TransactionDT":dt,
           "TransactionAmt":amount, "card1":card, "card2":np.where(card%2,219,101),
           "addr1":np.where(card%2,140,170), "P_emaildomain":payer, "R_emaildomain":receiver,
           "ProductCD":product, "isFraud":(rng.random(n)<probabilities).astype(int)})

def train_demo(out):
    """Fit identical preprocessing + XGBoost family using only synthetic rows."""
    directory=Path(out);directory.mkdir(parents=True,exist_ok=True)
    frame=generate_training_rows()
    split=int(len(frame)*.8)
    train,valid=frame.iloc[:split],frame.iloc[split:]
    prep=FraudPreprocessor().fit(train)
    model=XGBClassifier(n_estimators=48,max_depth=4,learning_rate=.12,random_state=42,
                        n_jobs=2,eval_metric="logloss")
    model.fit(prep.transform(train,use_engineered=False),train["isFraud"].to_numpy())
    p=model.predict_proba(prep.transform(valid,use_engineered=False))[:,1]
    cutoff=find_cost_optimal_threshold(valid["isFraud"].to_numpy(),p,10,2)["threshold"]
    joblib.dump(prep,directory/"preprocessor.joblib")
    joblib.dump({"model":model,"model_version":MODEL_VERSION,"threshold":cutoff,
        "keep_isolation_forest":False,"use_engineered":False,"feature_names":prep.feature_names_no_eng_},directory/"model_bundle.joblib")
    return directory
