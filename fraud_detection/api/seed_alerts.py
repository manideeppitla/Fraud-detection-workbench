from __future__ import annotations

import json
import logging

import pandas as pd

from fraud_detection.api.database import (
    PredictionRecord,
    ReviewRecord,
    TransactionRecord,
    get_session_factory,
    init_db,
)
from fraud_detection.config import load_config, resolve_path

logger = logging.getLogger(__name__)


def seed_initial_alerts(max_records: int = 50) -> int:
    """
    Seed database with top flagged examples from results/metrics.json and
    matching raw metadata from test_features.parquet if the DB is currently empty.
    """
    init_db()
    SessionLocal = get_session_factory()
    cfg = load_config()
    metrics_path = resolve_path(cfg["outputs"]["metrics_path"])
    if not metrics_path.exists():
        logger.warning("metrics.json not found; skipping seed.")
        return 0

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    examples = metrics.get("shap", {}).get("top_flagged_examples", [])[:max_records]
    threshold = float(metrics["cost_thresholding"]["validation_optimal"]["threshold"])
    model_version = cfg["outputs"]["model_version"]

    test_path = resolve_path(cfg["data"]["processed_dir"]) / "test_features.parquet"
    lookup = {}
    if test_path.exists():
        tx_ids = {int(e["transaction_id"]) for e in examples}
        df = pd.read_parquet(
            test_path,
            columns=["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "card2", "addr1", "P_emaildomain", "R_emaildomain"],
        )
        sub = df[df["TransactionID"].isin(tx_ids)]
        for _, row in sub.iterrows():
            lookup[int(row["TransactionID"])] = row

    inserted = 0
    with SessionLocal() as db:
        if db.query(PredictionRecord).count() > 0:
            logger.info("Database already populated; skipping seed.")
            return 0

        for ex in examples:
            tx_id = int(ex["transaction_id"])
            row = lookup.get(tx_id)
            tx_rec = TransactionRecord(
                transaction_id=tx_id,
                transaction_dt=int(ex["transaction_dt"]),
                transaction_amt=float(ex["transaction_amt"]),
                product_cd=str(row["ProductCD"]) if row is not None and pd.notna(row["ProductCD"]) else None,
                card1=int(row["card1"]) if row is not None and pd.notna(row["card1"]) else None,
                card2=float(row["card2"]) if row is not None and pd.notna(row["card2"]) else None,
                addr1=float(row["addr1"]) if row is not None and pd.notna(row["addr1"]) else None,
                p_emaildomain=str(row["P_emaildomain"]) if row is not None and pd.notna(row["P_emaildomain"]) else None,
                r_emaildomain=str(row["R_emaildomain"]) if row is not None and pd.notna(row["R_emaildomain"]) else None,
                raw_features={},
            )
            db.add(tx_rec)
            db.flush()

            pred_rec = PredictionRecord(
                transaction_pk=tx_rec.id,
                transaction_id=tx_id,
                score=float(ex["score"]),
                threshold_used=threshold,
                is_flagged=bool(ex["score"] >= threshold),
                model_version=model_version,
                reasons=ex["top_reasons"],
            )
            db.add(pred_rec)
            db.flush()

            db.add(ReviewRecord(prediction_id=pred_rec.id, status="pending"))
            inserted += 1

        db.commit()
    logger.info("Seeded %d flagged transactions into database.", inserted)
    return inserted


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(f"Seeded {seed_initial_alerts()} alerts.")
