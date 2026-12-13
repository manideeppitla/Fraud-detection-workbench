from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from fraud_detection.api.database import Base, PredictionRecord, ReviewRecord, TransactionRecord, get_db
from fraud_detection.api.routes import app, get_scorer


class _DummyScorer:
    def score_request(self, req: Any, db: Any) -> dict[str, Any]:
        # Verify strictly prior DB query works without error
        prior_cnt = (
            db.query(TransactionRecord)
            .filter(TransactionRecord.card1 == req.card1, TransactionRecord.transaction_dt < req.transaction_dt)
            .count()
        )
        score = min(0.99, 0.2 + 0.001 * req.transaction_amt + 0.05 * prior_cnt)
        threshold = 0.5
        return {
            "score": round(score, 6),
            "threshold_used": threshold,
            "is_flagged": bool(score >= threshold),
            "model_version": "test-v1",
            "reasons": [
                {"feature": "TransactionAmt", "value": float(req.transaction_amt), "shap_value": 0.42, "direction": "increases_risk"},
                {"feature": "card1_prior_tx_count", "value": float(prior_cnt), "shap_value": 0.15, "direction": "increases_risk"},
                {"feature": "tx_hour", "value": float((req.transaction_dt // 3600) % 24), "shap_value": -0.04, "direction": "decreases_risk"},
            ],
        }


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_fraud.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_scorer] = lambda: _DummyScorer()

    with TestClient(app) as c:
        yield c, TestingSessionLocal

    app.dependency_overrides.clear()
    engine.dispose()


def test_api_validation_rejects_bad_payloads(client):
    c, _ = client
    # Negative amount
    r1 = c.post("/score", json={"transaction_id": 1, "transaction_dt": 100, "transaction_amt": -5.0})
    assert r1.status_code == 422

    # Negative transaction_dt
    r2 = c.post("/score", json={"transaction_id": 2, "transaction_dt": -1, "transaction_amt": 50.0})
    assert r2.status_code == 422

    # Missing required fields
    r3 = c.post("/score", json={"transaction_id": 3})
    assert r3.status_code == 422


def test_score_alerts_and_review_db_roundtrip(client):
    c, SessionLocal = client

    # Non-flagged low-amount tx
    r_low = c.post(
        "/score",
        json={
            "transaction_id": 1001,
            "transaction_dt": 1000,
            "transaction_amt": 10.0,
            "card1": 555,
            "p_emaildomain": "gmail.com",
        },
    )
    assert r_low.status_code == 201
    assert r_low.json()["is_flagged"] is False

    # Flagged high-amount tx 1
    r_high1 = c.post(
        "/score",
        json={
            "transaction_id": 1002,
            "transaction_dt": 2000,
            "transaction_amt": 450.0,
            "card1": 555,
            "p_emaildomain": "gmail.com",
        },
    )
    assert r_high1.status_code == 201
    b1 = r_high1.json()
    assert b1["is_flagged"] is True
    assert len(b1["reasons"]) == 3

    # Flagged higher-amount tx 2
    r_high2 = c.post(
        "/score",
        json={
            "transaction_id": 1003,
            "transaction_dt": 3000,
            "transaction_amt": 700.0,
            "card1": 777,
            "p_emaildomain": "fraud.org",
        },
    )
    assert r_high2.status_code == 201
    b2 = r_high2.json()
    assert b2["is_flagged"] is True

    # GET /alerts sorted by risk descending
    r_alerts = c.get("/alerts")
    assert r_alerts.status_code == 200
    alerts_data = r_alerts.json()
    assert alerts_data["count"] == 2
    assert alerts_data["alerts"][0]["transaction_id"] == 1003
    assert alerts_data["alerts"][1]["transaction_id"] == 1002

    # Search filter
    r_search = c.get("/alerts?search=fraud.org")
    assert r_search.status_code == 200
    assert r_search.json()["count"] == 1

    # PATCH /alerts/{id} validation error on invalid status & blank reviewer
    bad_patch = c.patch(f"/alerts/{b1['prediction_id']}", json={"status": "unknown", "reviewer": "alice"})
    assert bad_patch.status_code == 422
    blank_rev = c.patch(f"/alerts/{b1['prediction_id']}", json={"status": "confirmed_fraud", "reviewer": "   "})
    assert blank_rev.status_code == 422

    # Valid PATCH /alerts/{id}
    ok_patch = c.patch(
        f"/alerts/{b1['prediction_id']}",
        json={"status": "confirmed_fraud", "reviewer": "analyst_1", "notes": "Velocity spike"},
    )
    assert ok_patch.status_code == 200
    assert ok_patch.json()["status"] == "confirmed_fraud"
    assert ok_patch.json()["reviewer"] == "analyst_1"

    # Verify DB persistence directly across all 3 tables
    with SessionLocal() as db:
        assert db.query(TransactionRecord).count() == 3
        assert db.query(PredictionRecord).count() == 3
        rev = db.query(ReviewRecord).filter(ReviewRecord.prediction_id == b1["prediction_id"]).one()
        assert rev.status == "confirmed_fraud"
        assert rev.reviewer == "analyst_1"

    # 404 for nonexistent alert
    r_404 = c.patch("/alerts/999999", json={"status": "false_alarm", "reviewer": "analyst_1"})
    assert r_404.status_code == 404
