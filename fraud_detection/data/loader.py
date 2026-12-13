from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from fraud_detection.config import resolve_path

logger = logging.getLogger(__name__)


def get_memory_info() -> dict[str, float]:
    """Return system total/available RAM and current process RSS in GB."""
    vm = psutil.virtual_memory()
    proc = psutil.Process()
    return {
        "total_ram_gb": round(vm.total / (1024**3), 2),
        "available_ram_gb": round(vm.available / (1024**3), 2),
        "process_rss_gb": round(proc.memory_info().rss / (1024**3), 3),
    }


def _build_transaction_dtypes(columns: list[str]) -> dict[str, Any]:
    """Build compact dtypes for train_transaction.csv before reading."""
    dtypes: dict[str, Any] = {}
    string_cols = {
        "ProductCD",
        "card4",
        "card6",
        "P_emaildomain",
        "R_emaildomain",
        "M1",
        "M2",
        "M3",
        "M4",
        "M5",
        "M6",
        "M7",
        "M8",
        "M9",
    }
    for col in columns:
        if col == "TransactionID" or col == "TransactionDT":
            dtypes[col] = "int32"
        elif col == "isFraud":
            dtypes[col] = "int8"
        elif col in string_cols:
            dtypes[col] = "object"
        else:
            dtypes[col] = "float32"
    return dtypes


def _build_identity_dtypes(columns: list[str]) -> dict[str, Any]:
    """Build compact dtypes for train_identity.csv before reading."""
    dtypes: dict[str, Any] = {}
    float_id_cols = {f"id_{i:02d}" for i in range(1, 12)} | {
        "id_13",
        "id_14",
        "id_17",
        "id_18",
        "id_19",
        "id_20",
        "id_21",
        "id_22",
        "id_24",
        "id_25",
        "id_26",
        "id_32",
    }
    for col in columns:
        norm_col = col.replace("id-", "id_")
        if col == "TransactionID":
            dtypes[col] = "int32"
        elif norm_col in float_id_cols:
            dtypes[col] = "float32"
        else:
            dtypes[col] = "object"
    return dtypes


def reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns safely to reduce memory footprint."""
    for col in df.columns:
        col_type = df[col].dtype
        if pd.api.types.is_integer_dtype(col_type):
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                df[col] = df[col].astype(np.int8)
            elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                df[col] = df[col].astype(np.int16)
            elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
        elif pd.api.types.is_float_dtype(col_type):
            df[col] = df[col].astype(np.float32)
    return df


def load_ieee_cis_data(
    transaction_path: str | Path,
    identity_path: str | Path,
    subsample_rows: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load IEEE-CIS transaction and identity tables with reduced dtypes."""
    tx_path = resolve_path(transaction_path)
    id_path = resolve_path(identity_path)

    if not tx_path.exists():
        raise FileNotFoundError(f"Missing required dataset file: {tx_path}")
    if not id_path.exists():
        raise FileNotFoundError(f"Missing required dataset file: {id_path}")

    mem_before = get_memory_info()
    logger.info("Memory before loading: %s", mem_before)

    tx_cols = pd.read_csv(tx_path, nrows=0).columns.tolist()
    id_cols = pd.read_csv(id_path, nrows=0).columns.tolist()

    tx_dtypes = _build_transaction_dtypes(tx_cols)
    id_dtypes = _build_identity_dtypes(id_cols)

    tx_df = pd.read_csv(tx_path, dtype=tx_dtypes, nrows=subsample_rows)
    id_df = pd.read_csv(id_path, dtype=id_dtypes)

    # Normalize id-XX column names if present
    id_df.columns = [c.replace("id-", "id_") for c in id_df.columns]

    df = tx_df.merge(id_df, on="TransactionID", how="left")
    del tx_df, id_df
    gc.collect()

    df = reduce_mem_usage(df)
    mem_after = get_memory_info()
    df_mem_mb = round(df.memory_usage(deep=False).sum() / (1024**2), 2)

    meta = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "subsampled": subsample_rows is not None,
        "subsample_rows": subsample_rows,
        "df_memory_mb": df_mem_mb,
        "memory_before": mem_before,
        "memory_after": mem_after,
    }
    logger.info("Loaded merged IEEE-CIS dataset: %s", meta)
    return df, meta
