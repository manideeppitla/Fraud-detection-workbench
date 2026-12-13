from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from fraud_detection.config import load_config, resolve_path, set_seed
from fraud_detection.evaluation.metrics import (
    compute_monthly_drift,
    evaluate_at_threshold,
    evaluate_predictions,
    find_cost_optimal_threshold,
)
from fraud_detection.features.engineering import FraudPreprocessor
from fraud_detection.models.explain import extract_top_k_shap_reasons

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def _plot_monthly_drift(monthly_rows: list[dict[str, Any]], out_path: Path) -> None:
    if not monthly_rows:
        return
    months = [r["month"] for r in monthly_rows]
    pr_auc = [r["pr_auc"] for r in monthly_rows]
    p1 = [r["precision_at_1pct"] for r in monthly_rows]
    r1 = [r["recall_at_1pct"] for r in monthly_rows]
    fr = [r["fraud_rate"] for r in monthly_rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(months, pr_auc, marker="o", label="PR-AUC", linewidth=2)
    axes[0].plot(months, r1, marker="s", label="Recall @ 1% Alert", linewidth=2)
    axes[0].set_title("Test Period Drift: PR-AUC & Recall@1%")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(months, p1, marker="^", color="tab:orange", label="Precision @ 1% Alert", linewidth=2)
    ax2 = axes[1].twinx()
    ax2.bar(months, fr, alpha=0.25, color="tab:red", label="Fraud Rate")
    axes[1].set_title("Precision@1% vs Monthly Fraud Rate")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Precision @ 1%")
    ax2.set_ylabel("Fraud Rate")
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper left")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_shap_summary(
    shap_values: np.ndarray,
    X_sample: np.ndarray,
    feature_names: list[str],
    out_path: Path,
) -> list[dict[str, Any]]:
    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        features=X_sample,
        feature_names=feature_names,
        max_display=20,
        show=False,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    top_idx = np.argsort(-mean_abs)[:15]
    return [
        {"feature": feature_names[int(i)], "mean_abs_shap": round(float(mean_abs[int(i)]), 6)}
        for i in top_idx
    ]


def run_training_and_evaluation(config_path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)

    pdir = resolve_path(cfg["data"]["processed_dir"])
    artifacts_dir = resolve_path(cfg["outputs"]["artifacts_dir"])
    results_dir = resolve_path(cfg["outputs"]["results_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading processed parquet splits and train-fitted preprocessor...")
    prep: FraudPreprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
    train_df = pd.read_parquet(pdir / "train_features.parquet")
    val_df = pd.read_parquet(pdir / "val_features.parquet")
    test_df = pd.read_parquet(pdir / "test_features.parquet")

    y_train = train_df["isFraud"].to_numpy(dtype=np.int64)
    y_val = val_df["isFraud"].to_numpy(dtype=np.int64)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int64)
    test_dt = test_df["TransactionDT"].to_numpy(dtype=np.int64)
    test_tx_id = test_df["TransactionID"].to_numpy(dtype=np.int64)
    test_amt = test_df["TransactionAmt"].to_numpy(dtype=np.float32)

    eval_cfg = cfg["evaluation"]
    alert_rate = float(eval_cfg["alert_rate"])
    missed_cost = float(eval_cfg["missed_fraud_cost"])
    false_alarm_cost = float(eval_cfg["false_alarm_cost"])

    # Compute class imbalance ratio on train ONLY
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    logger.info("Train class balance: pos=%d, neg=%d, scale_pos_weight=%.2f", n_pos, n_neg, scale_pos_weight)

    # ------------------------------------------------------------------
    # 1. Prepare matrices WITH engineered features (train-only stats)
    # ------------------------------------------------------------------
    X_train_scaled = prep.transform(train_df, use_engineered=True, scale=True)
    X_val_scaled = prep.transform(val_df, use_engineered=True, scale=True)
    X_test_scaled = prep.transform(test_df, use_engineered=True, scale=True)

    # --- Logistic Regression (tuned on val ONLY) ---
    best_lr_model = None
    best_lr_val_pr = -1.0
    best_lr_params: dict[str, Any] = {}
    for c_val in cfg["models"]["logistic_regression"]["C_grid"]:
        lr = LogisticRegression(
            C=float(c_val),
            class_weight="balanced",
            max_iter=int(cfg["models"]["logistic_regression"]["max_iter"]),
            solver="lbfgs",
            random_state=seed,
        )
        lr.fit(X_train_scaled, y_train)
        val_prob = lr.predict_proba(X_val_scaled)[:, 1]
        val_metrics = evaluate_predictions(y_val, val_prob, alert_rate=alert_rate)
        logger.info("LogReg C=%s -> val PR-AUC=%.4f, val R@1%%=%.4f", c_val, val_metrics["pr_auc"], val_metrics["recall_at_1pct"])
        if val_metrics["pr_auc"] > best_lr_val_pr:
            best_lr_val_pr = val_metrics["pr_auc"]
            best_lr_model = lr
            best_lr_params = {"C": float(c_val), "val_metrics": val_metrics}

    lr_test_prob = best_lr_model.predict_proba(X_test_scaled)[:, 1]
    del X_train_scaled, X_val_scaled, X_test_scaled
    gc.collect()

    # Unscaled float32 matrices for tree models; free raw DataFrames immediately
    X_train = prep.transform(train_df, use_engineered=True, scale=False)
    X_val = prep.transform(val_df, use_engineered=True, scale=False)
    X_test = prep.transform(test_df, use_engineered=True, scale=False)
    del train_df, val_df, test_df
    gc.collect()
    feat_names = prep.get_feature_names(use_engineered=True)
    no_eng_names = set(prep.get_feature_names(use_engineered=False))
    no_eng_idx = np.array([i for i, f in enumerate(feat_names) if f in no_eng_names], dtype=np.int64)

    # --- Random Forest (tuned on val ONLY) ---
    best_rf_model = None
    best_rf_val_pr = -1.0
    best_rf_params: dict[str, Any] = {}
    rf_cfg = cfg["models"]["random_forest"]
    for n_est in rf_cfg["n_estimators_grid"]:
        for depth in rf_cfg["max_depth_grid"]:
            rf = RandomForestClassifier(
                n_estimators=int(n_est),
                max_depth=int(depth),
                min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
                class_weight="balanced_subsample",
                n_jobs=int(rf_cfg["n_jobs"]),
                random_state=seed,
            )
            rf.fit(X_train, y_train)
            val_prob = rf.predict_proba(X_val)[:, 1]
            val_metrics = evaluate_predictions(y_val, val_prob, alert_rate=alert_rate)
            logger.info("RF n=%s depth=%s -> val PR-AUC=%.4f, val R@1%%=%.4f", n_est, depth, val_metrics["pr_auc"], val_metrics["recall_at_1pct"])
            if val_metrics["pr_auc"] > best_rf_val_pr:
                best_rf_val_pr = val_metrics["pr_auc"]
                best_rf_model = rf
                best_rf_params = {"n_estimators": int(n_est), "max_depth": int(depth), "val_metrics": val_metrics}

    rf_test_prob = best_rf_model.predict_proba(X_test)[:, 1]
    del best_rf_model
    gc.collect()

    # --- XGBoost WITH engineered features (tuned on val ONLY) ---
    best_xgb_model = None
    best_xgb_val_pr = -1.0
    best_xgb_params: dict[str, Any] = {}
    best_xgb_val_prob = None
    xgb_cfg = cfg["models"]["xgboost"]
    for n_est in xgb_cfg["n_estimators_grid"]:
        for depth in xgb_cfg["max_depth_grid"]:
            for lr_rate in xgb_cfg["learning_rate_grid"]:
                xgb = XGBClassifier(
                    n_estimators=int(n_est),
                    max_depth=int(depth),
                    learning_rate=float(lr_rate),
                    subsample=float(xgb_cfg["subsample"]),
                    colsample_bytree=float(xgb_cfg["colsample_bytree"]),
                    scale_pos_weight=scale_pos_weight,
                    tree_method="hist",
                    eval_metric="aucpr",
                    n_jobs=int(xgb_cfg["n_jobs"]),
                    random_state=seed,
                )
                xgb.fit(X_train, y_train)
                val_prob = xgb.predict_proba(X_val)[:, 1]
                val_metrics = evaluate_predictions(y_val, val_prob, alert_rate=alert_rate)
                logger.info(
                    "XGB n=%s depth=%s lr=%s -> val PR-AUC=%.4f, val R@1%%=%.4f",
                    n_est,
                    depth,
                    lr_rate,
                    val_metrics["pr_auc"],
                    val_metrics["recall_at_1pct"],
                )
                if val_metrics["pr_auc"] > best_xgb_val_pr:
                    best_xgb_val_pr = val_metrics["pr_auc"]
                    best_xgb_model = xgb
                    best_xgb_val_prob = val_prob
                    best_xgb_params = {
                        "n_estimators": int(n_est),
                        "max_depth": int(depth),
                        "learning_rate": float(lr_rate),
                        "val_metrics": val_metrics,
                    }

    # --- Optional Isolation Forest feature (keep ONLY if improves val recall@1%) ---
    iso_cfg = cfg["models"]["isolation_forest"]
    iso = IsolationForest(
        n_estimators=int(iso_cfg["n_estimators"]),
        max_samples=min(int(iso_cfg["max_samples"]), len(X_train)),
        contamination=float(iso_cfg["contamination"]),
        n_jobs=int(iso_cfg["n_jobs"]),
        random_state=seed,
    )
    iso.fit(X_train)
    iso_train = (-iso.score_samples(X_train)).astype(np.float32).reshape(-1, 1)
    iso_val = (-iso.score_samples(X_val)).astype(np.float32).reshape(-1, 1)

    X_train_iso = np.hstack([X_train, iso_train])
    X_val_iso = np.hstack([X_val, iso_val])

    xgb_iso = XGBClassifier(
        n_estimators=best_xgb_params["n_estimators"],
        max_depth=best_xgb_params["max_depth"],
        learning_rate=best_xgb_params["learning_rate"],
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="aucpr",
        n_jobs=int(xgb_cfg["n_jobs"]),
        random_state=seed,
    )
    xgb_iso.fit(X_train_iso, y_train)
    xgb_iso_val_prob = xgb_iso.predict_proba(X_val_iso)[:, 1]
    xgb_iso_val_metrics = evaluate_predictions(y_val, xgb_iso_val_prob, alert_rate=alert_rate)

    base_val_r1 = best_xgb_params["val_metrics"]["recall_at_1pct"]
    iso_val_r1 = xgb_iso_val_metrics["recall_at_1pct"]
    keep_iso = bool(iso_val_r1 > base_val_r1)
    logger.info(
        "Isolation Forest check on val: base recall@1%%=%.6f vs with_iso recall@1%%=%.6f -> keep=%s",
        base_val_r1,
        iso_val_r1,
        keep_iso,
    )

    if keep_iso:
        iso_test = (-iso.score_samples(X_test)).astype(np.float32).reshape(-1, 1)
        X_test_final = np.hstack([X_test, iso_test])
        final_xgb_model = xgb_iso
        final_val_prob = xgb_iso_val_prob
        final_feature_names = feat_names + ["iso_anomaly_score"]
        joblib.dump(iso, artifacts_dir / "isolation_forest.joblib")
    else:
        X_test_final = X_test
        final_xgb_model = best_xgb_model
        final_val_prob = best_xgb_val_prob
        final_feature_names = feat_names
        del xgb_iso, iso

    del X_train_iso, X_val_iso
    gc.collect()

    # ------------------------------------------------------------------
    # 3. Ablation: XGBoost WITHOUT engineered features (best config)
    # ------------------------------------------------------------------
    X_train_no_eng = X_train[:, no_eng_idx]
    X_val_no_eng = X_val[:, no_eng_idx]
    X_test_no_eng = X_test[:, no_eng_idx]

    del X_train, X_val
    gc.collect()

    # ------------------------------------------------------------------
    # 2. Cost-based threshold chosen on VALIDATION ONLY
    # ------------------------------------------------------------------
    val_threshold_stats = find_cost_optimal_threshold(
        y_val,
        final_val_prob,
        missed_fraud_cost=missed_cost,
        false_alarm_cost=false_alarm_cost,
    )
    chosen_threshold = float(val_threshold_stats["threshold"])
    logger.info("Cost-optimal threshold on validation: %s", val_threshold_stats)

    xgb_no_eng = XGBClassifier(
        n_estimators=best_xgb_params["n_estimators"],
        max_depth=best_xgb_params["max_depth"],
        learning_rate=best_xgb_params["learning_rate"],
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="aucpr",
        n_jobs=int(xgb_cfg["n_jobs"]),
        random_state=seed,
    )
    xgb_no_eng.fit(X_train_no_eng, y_train)
    xgb_no_eng_val_prob = xgb_no_eng.predict_proba(X_val_no_eng)[:, 1]
    xgb_no_eng_val_metrics = evaluate_predictions(y_val, xgb_no_eng_val_prob, alert_rate=alert_rate)
    xgb_no_eng_test_prob = xgb_no_eng.predict_proba(X_test_no_eng)[:, 1]
    del X_train_no_eng, X_val_no_eng, X_test_no_eng, xgb_no_eng
    gc.collect()

    # ------------------------------------------------------------------
    # 4. Single final evaluation pass on TEST split
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    naive_test_prob = rng.uniform(0.0, 1.0, size=len(y_test))
    final_test_prob = final_xgb_model.predict_proba(X_test_final)[:, 1]

    test_results = {
        "naive_random_baseline": evaluate_predictions(y_test, naive_test_prob, alert_rate=alert_rate),
        "logistic_regression": evaluate_predictions(y_test, lr_test_prob, alert_rate=alert_rate),
        "random_forest": evaluate_predictions(y_test, rf_test_prob, alert_rate=alert_rate),
        "xgboost_no_engineered_features": evaluate_predictions(y_test, xgb_no_eng_test_prob, alert_rate=alert_rate),
        "xgboost_final": evaluate_predictions(y_test, final_test_prob, alert_rate=alert_rate),
    }
    test_threshold_eval = evaluate_at_threshold(
        y_test,
        final_test_prob,
        threshold=chosen_threshold,
        missed_fraud_cost=missed_cost,
        false_alarm_cost=false_alarm_cost,
    )

    # ------------------------------------------------------------------
    # 5. Monthly drift on TEST split
    # ------------------------------------------------------------------
    monthly_drift = compute_monthly_drift(
        transaction_dt=test_dt,
        y_true=y_test,
        y_score=final_test_prob,
        threshold=chosen_threshold,
        reference_start_date=cfg["data"]["reference_start_date"],
        alert_rate=alert_rate,
    )
    _plot_monthly_drift(monthly_drift, resolve_path(cfg["outputs"]["drift_plot_path"]))

    # ------------------------------------------------------------------
    # 6. SHAP global summary + top-3 reasons per flagged transaction
    # ------------------------------------------------------------------
    explainer = shap.TreeExplainer(final_xgb_model)
    sample_n = min(int(eval_cfg["shap_sample_size"]), len(X_test_final))
    sample_idx = rng.choice(len(X_test_final), size=sample_n, replace=False)
    X_shap = X_test_final[sample_idx]
    shap_vals = explainer.shap_values(X_shap)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    top_global_shap = _plot_shap_summary(
        shap_vals,
        X_shap,
        final_feature_names,
        resolve_path(cfg["outputs"]["shap_plot_path"]),
    )

    # Top-10 flagged test transactions with top-3 SHAP reasons
    top_flagged_pos = np.argsort(-final_test_prob, kind="mergesort")[:10]
    flagged_shap_vals = explainer.shap_values(X_test_final[top_flagged_pos])
    if isinstance(flagged_shap_vals, list):
        flagged_shap_vals = flagged_shap_vals[1]

    top_flagged_examples = []
    for i, pos in enumerate(top_flagged_pos):
        reasons = extract_top_k_shap_reasons(
            flagged_shap_vals[i],
            X_test_final[pos],
            final_feature_names,
            top_k=int(eval_cfg["top_k_reasons"]),
        )
        top_flagged_examples.append(
            {
                "transaction_id": int(test_tx_id[pos]),
                "transaction_dt": int(test_dt[pos]),
                "transaction_amt": round(float(test_amt[pos]), 2),
                "is_fraud": int(y_test[pos]),
                "score": round(float(final_test_prob[pos]), 6),
                "top_reasons": reasons,
            }
        )

    # Save final model bundle for API serving
    model_bundle = {
        "model": final_xgb_model,
        "model_version": cfg["outputs"]["model_version"],
        "threshold": chosen_threshold,
        "keep_isolation_forest": keep_iso,
        "feature_names": final_feature_names,
    }
    joblib.dump(model_bundle, artifacts_dir / "model_bundle.joblib")

    # Save final metrics JSON
    metrics_payload = {
        "dataset": {
            "name": "IEEE-CIS Fraud Detection (real train_transaction + train_identity)",
            "total_rows": int(len(y_train) + len(y_val) + len(y_test)),
            "train_rows": int(len(y_train)),
            "val_rows": int(len(y_val)),
            "test_rows": int(len(y_test)),
            "test_fraud_count": int(y_test.sum()),
            "test_fraud_rate": round(float(y_test.mean()), 6),
            "subsampled": False,
        },
        "validation_selection": {
            "logistic_regression": best_lr_params,
            "random_forest": best_rf_params,
            "xgboost_with_engineered": best_xgb_params,
            "xgboost_no_engineered": xgb_no_eng_val_metrics,
            "isolation_forest_check": {
                "base_val_recall_at_1pct": base_val_r1,
                "with_iso_val_recall_at_1pct": iso_val_r1,
                "kept_isolation_forest": keep_iso,
            },
        },
        "cost_thresholding": {
            "missed_fraud_cost": missed_cost,
            "false_alarm_cost": false_alarm_cost,
            "validation_optimal": val_threshold_stats,
            "test_at_validation_threshold": test_threshold_eval,
        },
        "test_metrics": test_results,
        "ablation_summary": {
            "with_engineered_features": test_results["xgboost_final"],
            "without_engineered_features": test_results["xgboost_no_engineered_features"],
            "pr_auc_delta": round(
                test_results["xgboost_final"]["pr_auc"] - test_results["xgboost_no_engineered_features"]["pr_auc"], 6
            ),
            "recall_at_1pct_delta": round(
                test_results["xgboost_final"]["recall_at_1pct"]
                - test_results["xgboost_no_engineered_features"]["recall_at_1pct"],
                6,
            ),
        },
        "monthly_drift_test": monthly_drift,
        "shap": {
            "sample_size": sample_n,
            "top_global_features": top_global_shap,
            "top_flagged_examples": top_flagged_examples,
        },
    }

    metrics_path = resolve_path(cfg["outputs"]["metrics_path"])
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    logger.info("Saved metrics to %s", metrics_path)
    return metrics_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = run_training_and_evaluation()
    print(json.dumps(out["test_metrics"], indent=2))
