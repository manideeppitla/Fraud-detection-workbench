from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.split import chronological_split


def test_chronological_split_no_overlap_and_strict_order():
    rng = np.random.default_rng(42)
    n = 100
    # Unsorted timestamps with occasional ties
    dts = rng.integers(1000, 1050, size=n)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1),
            "TransactionDT": dts,
            "isFraud": rng.integers(0, 2, size=n),
        }
    )

    train_df, val_df, test_df = chronological_split(df, 0.6, 0.2, 0.2)

    assert len(train_df) + len(val_df) + len(test_df) == n
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0

    # Strict temporal separation (no overlap even at boundaries)
    assert train_df["TransactionDT"].max() < val_df["TransactionDT"].min()
    assert val_df["TransactionDT"].max() < test_df["TransactionDT"].min()

    # Each split is monotonically ordered
    assert train_df["TransactionDT"].is_monotonic_increasing
    assert val_df["TransactionDT"].is_monotonic_increasing
    assert test_df["TransactionDT"].is_monotonic_increasing

    # Zero ID overlap across splits
    train_ids = set(train_df["TransactionID"])
    val_ids = set(val_df["TransactionID"])
    test_ids = set(test_df["TransactionID"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_chronological_split_rejects_bad_fractions():
    df = pd.DataFrame({"TransactionID": [1, 2, 3], "TransactionDT": [10, 20, 30], "isFraud": [0, 1, 0]})
    with pytest.raises(ValueError):
        chronological_split(df, 0.5, 0.2, 0.2)
