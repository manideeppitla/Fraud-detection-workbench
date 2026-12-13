from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.config import load_config, resolve_path, set_seed
from fraud_detection.data.loader import load_ieee_cis_data

logger = logging.getLogger(__name__)


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
    time_col: str = "TransactionDT",
    id_col: str = "TransactionID",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame strictly chronologically by time_col (no shuffling).
    Boundary cuts snap to the right edge of equal timestamps so that
    max(train[time_col]) < min(val[time_col]) and max(val[time_col]) < min(test[time_col]).
    """
    if not np.isclose(train_frac + val_frac + test_frac, 1.0, atol=1e-6):
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0")
    if time_col not in df.columns:
        raise KeyError(f"Missing time column: {time_col}")

    sort_cols = [time_col, id_col] if id_col in df.columns else [time_col]
    df_sorted = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    n = len(df_sorted)
    if n < 3:
        raise ValueError("Need at least 3 rows to form train/val/test splits.")

    dt_vals = df_sorted[time_col].to_numpy()

    raw_train_idx = max(0, min(n - 3, int(n * train_frac) - 1))
    t_train_cut = dt_vals[raw_train_idx]
    train_end = int(np.searchsorted(dt_vals, t_train_cut, side="right"))

    raw_val_idx = max(train_end, min(n - 2, int(n * (train_frac + val_frac)) - 1))
    t_val_cut = dt_vals[raw_val_idx]
    val_end = int(np.searchsorted(dt_vals, t_val_cut, side="right"))

    # Safety fallback if huge timestamp tie exhausted remaining rows
    if train_end == 0 or val_end <= train_end or val_end >= n:
        raise ValueError(
            f"Unable to produce non-overlapping non-empty chronological splits: "
            f"n={n}, train_end={train_end}, val_end={val_end}"
        )

    train_df = df_sorted.iloc[:train_end].copy()
    val_df = df_sorted.iloc[train_end:val_end].copy()
    test_df = df_sorted.iloc[val_end:].copy()

    return train_df, val_df, test_df


def summarize_split(name: str, df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary stats for a split."""
    return {
        "split": name,
        "rows": int(len(df)),
        "fraud_count": int(df["isFraud"].sum()),
        "fraud_rate": round(float(df["isFraud"].mean()), 6),
        "min_dt": int(df["TransactionDT"].min()),
        "max_dt": int(df["TransactionDT"].max()),
        "min_tx_id": int(df["TransactionID"].min()),
        "max_tx_id": int(df["TransactionID"].max()),
    }


def run_data_pipeline(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load IEEE-CIS data, perform strict chronological split, and persist parquet files."""
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    data_cfg = cfg["data"]
    df, load_meta = load_ieee_cis_data(
        transaction_path=data_cfg["train_transaction_path"],
        identity_path=data_cfg["train_identity_path"],
        subsample_rows=data_cfg.get("subsample_rows"),
    )

    train_df, val_df, test_df = chronological_split(
        df,
        train_frac=data_cfg["train_frac"],
        val_frac=data_cfg["val_frac"],
        test_frac=data_cfg["test_frac"],
    )

    out_dir = resolve_path(data_cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(out_dir / "train.parquet", index=False)
    val_df.to_parquet(out_dir / "val.parquet", index=False)
    test_df.to_parquet(out_dir / "test.parquet", index=False)

    summary = {
        "load_meta": load_meta,
        "splits": {
            "train": summarize_split("train", train_df),
            "val": summarize_split("val", val_df),
            "test": summarize_split("test", test_df),
        },
    }

    with open(out_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    info = run_data_pipeline()
    print(json.dumps(info, indent=2))
