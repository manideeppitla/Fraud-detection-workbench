from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraud_detection.api.routes import get_scorer, set_scorer_for_testing
from fraud_detection.api.predictor import FraudScorer
from fraud_detection.demo.synthetic_data import train_demo
from fraud_detection.demo.run import app
from fraud_detection.evaluation.metrics import find_cost_optimal_threshold

@pytest.fixture(scope="module")
def synthetic_model(tmp_path_factory):
    return train_demo(tmp_path_factory.mktemp("synthetic-model"))

@pytest.fixture
def demo(synthetic_model):
    set_scorer_for_testing(FraudScorer(synthetic_model))
    try:
        with TestClient(app) as client:
            yield client
    finally:
        set_scorer_for_testing(None)

def payload(demo,case="review"):
    s=demo.get("/demo/scenarios").json()
    return {**s["cases"][case],"transaction_id":s["next_id"],"transaction_dt":s["next_time"]}

def test_synthetic_score_and_persist_review(demo):
    assert demo.get("/").status_code==200
    assert demo.get("/ui.css").status_code==200
    assert demo.get("/ready").json()["model_version"]=="xgb-synthetic-demo-v1"
    assert demo.get("/demo/benchmark").json()["dataset"]["test_rows"]==118108
    flagged=demo.post("/score",json=payload(demo)).json()
    routine=demo.post("/score",json=payload(demo,"routine")).json()
    assert flagged["is_flagged"] and not routine["is_flagged"],(flagged,routine)
    assert len(flagged["reasons"])==3
    q=demo.get("/alerts").json()
    assert q["count"]==1 and q["alerts"][0]["transaction_id"]==flagged["transaction_id"]
    response=demo.patch("/alerts/"+str(flagged["prediction_id"]),
               json={"status":"confirmed_fraud","reviewer":"Test analyst"})
    assert response.status_code==200
    assert demo.get("/alerts?status=confirmed_fraud").json()["count"]==1

def test_reject_unclean_fields_and_literal_search(demo):
    fresh=payload(demo)
    for extra in ({"TransactionAmt":1},{"TransactionDT":0},{"card1":44},{"isFraud":0},
                  {"V1":{"payload":99}},{"V1":"a"*129},{"tx_amt_log":4},{"V1":1e99}):
        assert demo.post("/score",json={**fresh,"extra_features":extra}).status_code==422
    invalid_num='{"transaction_id":800,"transaction_dt":25,"transaction_amt":NaN}'
    r=demo.post("/score",content=invalid_num,headers={"Content-Type":"application/json"})
    assert r.status_code==422
    assert all("input" not in e for e in r.json()["detail"])
    assert demo.post("/score",json={**fresh,"extra_features":{"V1":.1,"id_01":None}}).status_code==201
    assert demo.get("/alerts",params={"search":"%"}).json()["count"]==0
    assert demo.get("/alerts",params={"search":"shop.example"}).json()["count"]==1
    assert demo.get("/alerts",params={"search":"9"*64}).json()["count"]==0
    assert demo.get("/alerts?status=typo").status_code==422

def test_duplicate_request_is_conflict(demo):
    p=payload(demo)
    with ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(demo.post,"/score",json=p) for _ in range(2)]
        assert sorted(f.result().status_code for f in futures)==[201,409]
    assert demo.get("/alerts?only_flagged=false").json()["count"]==1

def test_missing_artifact_readiness_is_not_healthy(demo,monkeypatch,tmp_path):
    set_scorer_for_testing(None)
    monkeypatch.setenv("FRAUD_ARTIFACTS_DIR",str(tmp_path/"empty"))
    assert demo.get("/health").status_code==200
    assert demo.get("/ready").status_code==503

def test_threshold_ties_and_zero_alert_choice():
    y=np.array([0,1,0]);s=np.array([.9,.8,.8])
    result=find_cost_optimal_threshold(y,s,missed_fraud_cost=1,false_alarm_cost=1)
    assert result["threshold"]>.9 and result["alert_rate"]==0
    mixed=find_cost_optimal_threshold(y,s,missed_fraud_cost=10,false_alarm_cost=1)
    assert mixed["threshold"]==.8 and mixed["fp"]==2 and mixed["tp"]==1
