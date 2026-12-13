from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def compute_top_k_alert_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    alert_rate: float = 0.01,
) -> dict[str, float]:
    """
    Compute precision and recall at the top `alert_rate` fraction of transactions
    ranked by descending y_score.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    n = len(y_t)
    if n == 0:
        raise ValueError("Empty y_true")
    if not (0.0 < alert_rate <= 1.0):
        raise ValueError("alert_rate must be in (0, 1]")

    k = max(1, int(round(alert_rate * n)))
    # Stable descending sort
    order = np.argsort(-y_s, kind="mergesort")
    top_idx = order[:k]
    tp = int(y_t[top_idx].sum())
    total_pos = int(y_t.sum())

    precision_at_k = float(tp / k)
    recall_at_k = float(tp / total_pos) if total_pos > 0 else 0.0
    return {
        "k_flagged": int(k),
        "tp_at_k": tp,
        "total_fraud": total_pos,
        "precision_at_1pct": round(precision_at_k, 6),
        "recall_at_1pct": round(recall_at_k, 6),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    alert_rate: float = 0.01,
) -> dict[str, Any]:
    """Compute PR-AUC and top-1% alert rate precision/recall."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    pr_auc = float(average_precision_score(y_t, y_s)) if y_t.sum() > 0 else 0.0
    top_k = compute_top_k_alert_metrics(y_t, y_s, alert_rate=alert_rate)
    return {
        "pr_auc": round(pr_auc, 6),
        **top_k,
    }


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    missed_fraud_cost: float = 100.0,
    false_alarm_cost: float = 5.0,
) -> dict[str, Any]:
    """Minimize validation cost across every distinct score, including no alerts.

    Scores that are tied move together. When costs tie, prefer fewer alerts.
    Preserve full threshold precision for consistent inference and test replay.
    """
    y_t = np.asarray(y_true)
    y_s = np.asarray(y_score, dtype=np.float64)
    if y_t.ndim != 1 or y_s.ndim != 1 or len(y_t) != len(y_s) or not len(y_t):
        raise ValueError("Expected equal-length, non-empty, one-dimensional labels and scores")
    if not np.isin(y_t, (0, 1)).all() or not np.isfinite(y_s).all() or ((y_s < 0) | (y_s > 1)).any():
        raise ValueError("Expected binary labels and finite scores in [0, 1]")
    if any(not np.isfinite(x) or x < 0 for x in (missed_fraud_cost, false_alarm_cost)):
        raise ValueError("Costs must be finite and non-negative")
    order = np.argsort(-y_s, kind="stable")
    score = y_s[order]
    ranked = y_t[order].astype(np.int64)
    ends = np.flatnonzero(np.r_[score[1:] != score[:-1], True])
    tp = np.r_[0, np.cumsum(ranked)[ends]]
    fp = np.r_[0, ends + 1] - tp
    thresholds = np.r_[np.nextafter(score[0], np.inf), score[ends]]
    cost = (ranked.sum() - tp) * missed_fraud_cost + fp * false_alarm_cost
    return evaluate_at_threshold(y_t, y_s, float(thresholds[np.argmin(cost)]),
                                 missed_fraud_cost, false_alarm_cost)


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    missed_fraud_cost: float = 100.0,
    false_alarm_cost: float = 5.0,
) -> dict[str, Any]:
    """Apply a fixed threshold (selected on validation) to evaluate test predictions."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    pred = y_s >= threshold

    tp = int(((pred == 1) & (y_t == 1)).sum())
    fp = int(((pred == 1) & (y_t == 0)).sum())
    fn = int(((pred == 0) & (y_t == 1)).sum())
    tn = int(((pred == 0) & (y_t == 0)).sum())
    cost = fn * missed_fraud_cost + fp * false_alarm_cost
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "total_cost": round(float(cost), 2),
        "cost_per_tx": round(float(cost / len(y_t)), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "alert_rate": round(float((tp + fp) / len(y_t)), 6),
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6),
    }


def compute_monthly_drift(
    transaction_dt: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    reference_start_date: str = "2017-12-01",
    alert_rate: float = 0.01,
) -> list[dict[str, Any]]:
    """Compute monthly PR-AUC, precision@1%, recall@1%, and threshold metrics on test."""
    origin = pd.Timestamp(reference_start_date)
    dates = origin + pd.to_timedelta(np.asarray(transaction_dt, dtype=np.int64), unit="s")
    df = pd.DataFrame(
        {
            "month": dates.strftime("%Y-%m"),
            "y_true": np.asarray(y_true, dtype=np.int64),
            "y_score": np.asarray(y_score, dtype=np.float64),
        }
    )

    monthly_rows: list[dict[str, Any]] = []
    for month, grp in df.groupby("month", sort=True):
        if len(grp) < 10:
            continue
        yt = grp["y_true"].to_numpy()
        ys = grp["y_score"].to_numpy()
        m_eval = evaluate_predictions(yt, ys, alert_rate=alert_rate)
        t_eval = evaluate_at_threshold(yt, ys, threshold=threshold)
        monthly_rows.append(
            {
                "month": str(month),
                "rows": int(len(grp)),
                "fraud_rate": round(float(yt.mean()), 6),
                "pr_auc": m_eval["pr_auc"],
                "precision_at_1pct": m_eval["precision_at_1pct"],
                "recall_at_1pct": m_eval["recall_at_1pct"],
                "threshold_precision": t_eval["precision"],
                "threshold_recall": t_eval["recall"],
                "threshold_alert_rate": t_eval["alert_rate"],
            }
        )
    return monthly_rows
