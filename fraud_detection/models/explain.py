from __future__ import annotations

from typing import Any

import numpy as np


def extract_top_k_shap_reasons(
    shap_values_row: np.ndarray,
    feature_values_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Extract top-K positive/magnitude SHAP contributing features for one transaction."""
    sv = np.asarray(shap_values_row, dtype=np.float64).ravel()
    fv = np.asarray(feature_values_row, dtype=np.float64).ravel()
    # Rank by absolute SHAP impact (preferring risk-increasing drivers when tied)
    top_idx = np.argsort(-np.abs(sv), kind="mergesort")[:top_k]
    reasons: list[dict[str, Any]] = []
    for idx in top_idx:
        reasons.append(
            {
                "feature": feature_names[int(idx)],
                "value": round(float(fv[int(idx)]), 4),
                "shap_value": round(float(sv[int(idx)]), 4),
                "direction": "increases_risk" if sv[int(idx)] >= 0 else "decreases_risk",
            }
        )
    return reasons


