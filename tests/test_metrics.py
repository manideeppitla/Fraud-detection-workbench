from __future__ import annotations

import numpy as np

from fraud_detection.evaluation.metrics import (
    compute_monthly_drift,
    compute_top_k_alert_metrics,
    evaluate_at_threshold,
    evaluate_predictions,
    find_cost_optimal_threshold,
)


def test_top_k_and_pr_auc_hand_checked():
    """
    Hand-checked example with N=100 rows, 4 positives, alert_rate=0.01 -> k=1.
    Highest score belongs to a true positive -> precision@1% = 1.0, recall@1% = 0.25.
    """
    y_true = np.zeros(100, dtype=int)
    y_true[[0, 1, 2, 3]] = 1

    y_score = np.linspace(0.01, 0.50, 100)
    # Put positive #0 at rank 1, #1 at rank 2, #2 at rank 5, #3 at rank 10
    y_score[0] = 0.99
    y_score[1] = 0.95
    y_score[2] = 0.80
    y_score[3] = 0.70

    m1 = compute_top_k_alert_metrics(y_true, y_score, alert_rate=0.01)
    assert m1["k_flagged"] == 1
    assert m1["tp_at_k"] == 1
    assert m1["precision_at_1pct"] == 1.0
    assert m1["recall_at_1pct"] == 0.25

    # Hand-checked PR-AUC (average_precision_score):
    # Positives are ranked 1, 2, 3, 4 (all above remaining 96 negatives!)
    # Because 0.99, 0.95, 0.80, 0.70 are all > max(0.50), precision at all 4 positives is 1.0 -> PR-AUC == 1.0
    full = evaluate_predictions(y_true, y_score, alert_rate=0.01)
    assert full["pr_auc"] == 1.0


def test_cost_optimal_threshold_hand_checked():
    """
    4 transactions: scores [0.1, 0.3, 0.7, 0.9], labels [0, 0, 1, 1].
    With missed_fraud_cost=100 and false_alarm_cost=5, threshold between 0.3 and 0.7
    gives 0 FN and 0 FP -> cost = 0.0.
    """
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.7, 0.9])
    res = find_cost_optimal_threshold(y_true, y_score, missed_fraud_cost=100.0, false_alarm_cost=5.0)
    assert res["total_cost"] == 0.0
    assert 0.3 < res["threshold"] <= 0.7

    eval_res = evaluate_at_threshold(y_true, y_score, threshold=res["threshold"], missed_fraud_cost=100.0, false_alarm_cost=5.0)
    assert eval_res["tp"] == 2
    assert eval_res["fp"] == 0
    assert eval_res["fn"] == 0
    assert eval_res["tn"] == 2


def test_monthly_drift_groups_by_month():
    # Two months: Dec 2017 (dt ~ 0..20 days) and Jan 2018 (dt ~ 35..50 days)
    dt = np.array([86400 * i for i in range(1, 12)] + [86400 * (35 + i) for i in range(1, 12)])
    y_true = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] + [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    y_score = np.array([0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.8] * 2)
    drift = compute_monthly_drift(dt, y_true, y_score, threshold=0.5, reference_start_date="2017-12-01")
    assert len(drift) == 2
    assert drift[0]["month"] == "2017-12"
    assert drift[1]["month"] == "2018-01"
