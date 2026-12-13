from __future__ import annotations

import logging
import os
from threading import Lock
from pathlib import Path
from typing import Any

from fraud_detection.models.artifacts import load_trusted_artifact
import numpy as np
import pandas as pd
from xgboost import DMatrix
from sqlalchemy.orm import Session

from fraud_detection.api.database import TransactionRecord
from fraud_detection.api.schemas import ScoreRequest
from fraud_detection.config import load_config, resolve_path
from fraud_detection.features.engineering import FraudPreprocessor
from fraud_detection.models.explain import extract_top_k_shap_reasons

logger = logging.getLogger(__name__)


class FraudScorer:
    """Loads trained FraudPreprocessor + XGBoost bundle and scores live requests."""

    def __init__(self, artifacts_dir: str | Path | None = None):
        cfg = load_config()
        adir = resolve_path(artifacts_dir or os.getenv("FRAUD_ARTIFACTS_DIR") or cfg["outputs"]["artifacts_dir"])
        self.prep: FraudPreprocessor = load_trusted_artifact(adir / "preprocessor.joblib")
        bundle = load_trusted_artifact(adir / "model_bundle.joblib")
        self.model = bundle["model"]
        self.use_engineered = bool(bundle.get("use_engineered", True))
        self.model_version: str = bundle["model_version"]
        self.threshold: float = float(bundle["threshold"])
        self.keep_iso: bool = bool(bundle["keep_isolation_forest"])
        self.feature_names: list[str] = list(bundle["feature_names"])
        self.iso_model = load_trusted_artifact(adir / "isolation_forest.joblib") if self.keep_iso else None
        self._predict_lock = Lock()
        self.top_k_reasons: int = int(cfg["evaluation"]["top_k_reasons"])

    def _compute_online_causal_features(self, req: ScoreRequest, db: Session) -> dict[str, float]:
        """Compute causal historical features using ONLY DB transactions with TransactionDT < req.transaction_dt."""
        dt = int(req.transaction_dt)
        amt = float(req.transaction_amt)
        feats: dict[str, float] = {
            "tx_hour": float((dt // 3600) % 24),
            "tx_dow": float((dt // 86400) % 7),
            "tx_amt_log": float(np.log1p(max(amt, 0.0))),
            "tx_amt_decimal": float(amt - np.floor(amt)),
            "email_domain_match": float(
                bool(req.p_emaildomain and req.r_emaildomain and req.p_emaildomain == req.r_emaildomain)
            ),
            "has_identity": float("id_01" in req.extra_features and req.extra_features["id_01"] is not None),
        }

        def _agg_entity(rows: list[TransactionRecord], prefix: str) -> None:
            if not rows:
                feats[f"{prefix}_prior_tx_count"] = 0.0
                feats[f"{prefix}_prior_amt_mean"] = np.nan
                feats[f"{prefix}_prior_amt_std"] = np.nan
                feats[f"{prefix}_amt_to_prior_mean"] = np.nan
                feats[f"{prefix}_amt_diff_prior_mean"] = np.nan
                feats[f"{prefix}_amt_zscore"] = np.nan
                feats[f"{prefix}_time_since_last_tx"] = np.nan
                feats[f"{prefix}_tx_rate_per_day"] = 0.0
                return
            amts = np.array([float(r.transaction_amt) for r in rows], dtype=np.float64)
            dts = np.array([int(r.transaction_dt) for r in rows], dtype=np.int64)
            cnt = float(len(amts))
            mean = float(np.mean(amts))
            std = float(np.std(amts)) if cnt >= 2 else np.nan
            last_dt = int(np.max(dts))
            first_dt = int(np.min(dts))
            span_days = max(0.0, (dt - first_dt) / 86400.0) + 1.0

            feats[f"{prefix}_prior_tx_count"] = cnt
            feats[f"{prefix}_prior_amt_mean"] = mean
            feats[f"{prefix}_prior_amt_std"] = std
            feats[f"{prefix}_amt_to_prior_mean"] = amt / (mean + 1.0)
            feats[f"{prefix}_amt_diff_prior_mean"] = amt - mean
            feats[f"{prefix}_amt_zscore"] = ((amt - mean) / (std + 1.0)) if np.isfinite(std) else np.nan
            feats[f"{prefix}_time_since_last_tx"] = float(dt - last_dt)
            feats[f"{prefix}_tx_rate_per_day"] = cnt / span_days

        # card1 prior history (strictly < dt)
        if req.card1 is not None:
            c1_rows = (
                db.query(TransactionRecord)
                .filter(TransactionRecord.card1 == req.card1, TransactionRecord.transaction_dt < dt)
                .all()
            )
            _agg_entity(c1_rows, "card1")
            dts = np.array([int(r.transaction_dt) for r in c1_rows], dtype=np.int64)
            amts = np.array([float(r.transaction_amt) for r in c1_rows], dtype=np.float64)
            mask_1h = dts >= (dt - 3600)
            mask_24h = dts >= (dt - 86400)
            c1h = float(mask_1h.sum()) if len(c1_rows) else 0.0
            c24h = float(mask_24h.sum()) if len(c1_rows) else 0.0
            s24h = float(amts[mask_24h].sum()) if len(c1_rows) else 0.0
            feats["card1_tx_count_1h"] = c1h
            feats["card1_tx_count_24h"] = c24h
            feats["card1_amt_sum_24h"] = s24h
            feats["card1_amt_to_24h_mean"] = (amt / ((s24h / c24h) + 1.0)) if c24h > 0 else np.nan

            # card_uid prior history
            uid_rows = [
                r for r in c1_rows if (int(r.card2) if r.card2 is not None else None) == req.card2
                and (int(r.addr1) if r.addr1 is not None else None) == req.addr1
            ]
            _agg_entity(uid_rows, "card_uid")
        else:
            _agg_entity([], "card1")
            _agg_entity([], "card_uid")
            feats["card1_tx_count_1h"] = 0.0
            feats["card1_tx_count_24h"] = 0.0
            feats["card1_amt_sum_24h"] = 0.0
            feats["card1_amt_to_24h_mean"] = np.nan

        if req.p_emaildomain:
            em_rows = (
                db.query(TransactionRecord)
                .filter(
                    TransactionRecord.p_emaildomain == req.p_emaildomain,
                    TransactionRecord.transaction_dt < dt,
                )
                .all()
            )
            _agg_entity(em_rows, "email")
        else:
            _agg_entity([], "email")

        return feats

    def score_request(self, req: ScoreRequest, db: Session) -> dict[str, Any]:
        row_dict: dict[str, Any] = {
            **req.extra_features,
            "TransactionID": req.transaction_id,
            "TransactionDT": req.transaction_dt,
            "TransactionAmt": req.transaction_amt,
            "ProductCD": req.product_cd,
            "card1": req.card1,
            "card2": req.card2,
            "addr1": req.addr1,
            "P_emaildomain": req.p_emaildomain,
            "R_emaildomain": req.r_emaildomain,
        }
        row_dict.update(self._compute_online_causal_features(req, db))

        row_df = pd.DataFrame([row_dict])
        X = self.prep.transform(row_df, use_engineered=self.use_engineered, scale=False)
        if self.iso_model is not None:
            iso_col = (-self.iso_model.score_samples(X)).astype(np.float32).reshape(-1, 1)
            X = np.hstack([X, iso_col])

        with self._predict_lock:
            prob = float(self.model.predict_proba(X)[0, 1])
            # Exact model-native TreeSHAP. The final column is the base margin.
            shap_vals = self.model.get_booster().predict(DMatrix(X), pred_contribs=True)[:, :-1]
        reasons = extract_top_k_shap_reasons(
            shap_vals[0],
            X[0],
            self.feature_names,
            top_k=self.top_k_reasons,
        )

        return {
            "score": prob,
            "threshold_used": self.threshold,
            "is_flagged": bool(prob >= self.threshold),
            "model_version": self.model_version,
            "reasons": reasons,
        }
