from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.features.engineering import (
    ENGINEERED_FEATURE_NAMES,
    FraudPreprocessor,
    compute_causal_features,
)


def _make_toy_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "TransactionDT": [1000, 2000, 2000, 5000, 10000, 90000],
            "TransactionAmt": [50.0, 100.0, 200.0, 150.0, 300.0, 999.0],
            "card1": [101, 101, 101, 101, 101, 101],
            "card2": [500.0, 500.0, 500.0, 500.0, 500.0, 500.0],
            "addr1": [300.0, 300.0, 300.0, 300.0, 300.0, 300.0],
            "P_emaildomain": ["gmail.com"] * 6,
            "R_emaildomain": ["gmail.com", None, "yahoo.com", "gmail.com", "gmail.com", "gmail.com"],
            "id_01": [0.0, np.nan, 0.0, 0.0, np.nan, 0.0],
            "isFraud": [0, 0, 1, 0, 1, 0],
        }
    )


def test_no_future_rows_leak_into_earlier_engineered_features():
    """
    Prove that altering or appending future rows (TransactionDT >= T_cut)
    never changes any engineered feature of rows with TransactionDT < T_cut,
    AND same-timestamp rows never leak into each other.
    """
    base_df = _make_toy_transactions()
    base_feats = compute_causal_features(base_df)

    # Perturb future rows (TransactionDT >= 5000) heavily and add extreme future rows
    perturbed_df = base_df.copy()
    perturbed_df.loc[perturbed_df["TransactionDT"] >= 5000, "TransactionAmt"] = 999999.0
    extra_future = pd.DataFrame(
        {
            "TransactionID": [100, 101],
            "TransactionDT": [5000, 120000],
            "TransactionAmt": [88888.0, 77777.0],
            "card1": [101, 101],
            "card2": [500.0, 500.0],
            "addr1": [300.0, 300.0],
            "P_emaildomain": ["gmail.com", "gmail.com"],
            "R_emaildomain": ["gmail.com", "gmail.com"],
            "id_01": [0.0, 0.0],
            "isFraud": [1, 1],
        }
    )
    perturbed_df = pd.concat([perturbed_df, extra_future], ignore_index=True)
    perturbed_feats = compute_causal_features(perturbed_df)

    early_base = base_feats[base_feats["TransactionDT"] < 5000].reset_index(drop=True)
    early_pert = perturbed_feats[perturbed_feats["TransactionDT"] < 5000].reset_index(drop=True)

    for col in ENGINEERED_FEATURE_NAMES:
        np.testing.assert_allclose(
            early_base[col].to_numpy(dtype=np.float64),
            early_pert[col].to_numpy(dtype=np.float64),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
            err_msg=f"Future leakage detected in column {col}",
        )

    # Also verify same-timestamp isolation at TransactionDT == 2000 (rows index 1 and 2):
    # Only row at TransactionDT == 1000 (amt=50.0) should be in their prior history!
    at_2000 = base_feats[base_feats["TransactionDT"] == 2000]
    assert np.all(at_2000["card1_prior_tx_count"].to_numpy() == 1.0)
    assert np.allclose(at_2000["card1_prior_amt_mean"].to_numpy(), 50.0)
    assert np.allclose(at_2000["card1_time_since_last_tx"].to_numpy(), 1000.0)


def test_preprocessor_fits_on_train_only():
    """
    Prove that FraudPreprocessor statistics (medians, category encodings, scalers)
    are invariant to changes in validation/test splits.
    """
    train_df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [10, 20, 30, 40],
            "TransactionAmt": [10.0, 20.0, 30.0, np.nan],
            "card1": [1, 1, 2, 2],
            "P_emaildomain": ["a.com", "a.com", "b.com", "a.com"],
            "isFraud": [0, 0, 1, 0],
        }
    )
    val_a = pd.DataFrame(
        {
            "TransactionID": [5, 6],
            "TransactionDT": [50, 60],
            "TransactionAmt": [1000.0, np.nan],
            "card1": [99, 99],
            "P_emaildomain": ["unseen.com", "a.com"],
            "isFraud": [0, 1],
        }
    )
    prep = FraudPreprocessor(drop_high_missing_thresh=0.9, max_categories=10).fit(train_df)

    # Median on train_df [10, 20, 30] is 20.0, regardless of val_a's 1000.0
    assert prep.num_medians_["TransactionAmt"] == 20.0
    # Unseen category in val_a gets ordinal=0 and freq=0.0
    X_val = prep.transform(val_a, use_engineered=False, scale=False)
    feat_names = prep.get_feature_names(use_engineered=False)
    amt_idx = feat_names.index("TransactionAmt")
    ord_idx = feat_names.index("P_emaildomain_ord")
    freq_idx = feat_names.index("P_emaildomain_freq")

    assert X_val[1, amt_idx] == 20.0  # imputed with train median
    assert X_val[0, ord_idx] == 0.0  # unseen category -> 0
    assert X_val[0, freq_idx] == 0.0  # unseen category freq -> 0.0
