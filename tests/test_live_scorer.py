from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from fraud_detection.api.database import Base, get_db
from fraud_detection.api.routes import app, set_scorer_for_testing
from fraud_detection.api.predictor import FraudScorer


@pytest.mark.skipif(
    not Path("artifacts/model_bundle.joblib").exists(),
    reason="Trained model artifacts not present",
)
def test_real_model_post_score_end_to_end(tmp_path):
    db_file = tmp_path / "live_test.db"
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
    set_scorer_for_testing(FraudScorer("artifacts"))

    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/score",
                json={
                    "transaction_id": 9900001,
                    "transaction_dt": 15900000,
                    "transaction_amt": 250.0,
                    "product_cd": "W",
                    "card1": 10409,
                    "card2": 111.0,
                    "addr1": 170.0,
                    "p_emaildomain": "gmail.com",
                },
            )
            assert r1.status_code == 201
            body = r1.json()
            assert 0.0 <= body["score"] <= 1.0
            assert len(body["reasons"]) == 3
            assert body["model_version"] == "xgb-ieee-v1"
    finally:
        app.dependency_overrides.clear()
        set_scorer_for_testing(None)
        engine.dispose()
