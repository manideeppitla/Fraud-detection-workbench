"""Replay original trusted local IEEE-CIS artifacts and emit aggregate evidence only."""
import argparse
import json
from pathlib import Path

from fraud_detection.models.artifacts import load_trusted_artifact
import numpy as np
import pandas as pd

from fraud_detection.evaluation.metrics import evaluate_at_threshold, evaluate_predictions

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True,help="Original local project directory")
    a=p.parse_args()
    artifacts=a.project/"artifacts"
    preprocessor=load_trusted_artifact(artifacts/"preprocessor.joblib")
    bundle=load_trusted_artifact(artifacts/"model_bundle.joblib")
    iso=load_trusted_artifact(artifacts/"isolation_forest.joblib") if bundle["keep_isolation_forest"] else None
    with (a.project/"results"/"metrics.json").open(encoding="utf-8-sig") as f:
        recorded=json.load(f)
    parquet=pd.read_parquet(a.project/"data"/"processed"/"test_features.parquet")
    preds=[]
    for i in range(0,len(parquet),8192):
        X=preprocessor.transform(parquet.iloc[i:i+8192],use_engineered=True,scale=False)
        if iso is not None:X=np.hstack([X,(-iso.score_samples(X)).astype(np.float32).reshape(-1,1)])
        preds.append(bundle["model"].predict_proba(X)[:,1])
    y=parquet["isFraud"].to_numpy()
    prob=np.concatenate(preds)
    m=evaluate_predictions(y,prob)
    costs=recorded["cost_thresholding"]
    at=evaluate_at_threshold(y,prob,bundle["threshold"],costs["missed_fraud_cost"],costs["false_alarm_cost"])
    baseline=recorded["test_metrics"]["xgboost_final"]
    match=all(m[k]==baseline[k] for k in ("pr_auc","k_flagged","tp_at_k","precision_at_1pct","recall_at_1pct"))
    print(json.dumps({"dataset":"existing IEEE-CIS chronological holdout","model":bundle["model_version"],"rows":len(y),
        "frauds":int(sum(y)),"ranking":m,"validation_threshold_on_test":at,"ranking_matches_recorded":match},indent=2))
    if not match:raise SystemExit("Replay did not match the original aggregate report.")

if __name__=="__main__":main()
