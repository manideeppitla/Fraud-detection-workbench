from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROW_LOCAL_FEATURES = [
    "tx_hour",
    "tx_dow",
    "tx_amt_log",
    "tx_amt_decimal",
    "email_domain_match",
    "has_identity",
]

CAUSAL_AGG_PREFIXES = ["card1", "card_uid", "email"]

ENGINEERED_FEATURE_NAMES = ROW_LOCAL_FEATURES + [
    "card1_prior_tx_count",
    "card1_prior_amt_mean",
    "card1_prior_amt_std",
    "card1_amt_to_prior_mean",
    "card1_amt_diff_prior_mean",
    "card1_amt_zscore",
    "card1_time_since_last_tx",
    "card1_tx_rate_per_day",
    "card1_tx_count_1h",
    "card1_tx_count_24h",
    "card1_amt_sum_24h",
    "card1_amt_to_24h_mean",
    "card_uid_prior_tx_count",
    "card_uid_prior_amt_mean",
    "card_uid_prior_amt_std",
    "card_uid_amt_to_prior_mean",
    "card_uid_amt_diff_prior_mean",
    "card_uid_amt_zscore",
    "card_uid_time_since_last_tx",
    "card_uid_tx_rate_per_day",
    "email_prior_tx_count",
    "email_prior_amt_mean",
    "email_prior_amt_std",
    "email_amt_to_prior_mean",
    "email_amt_diff_prior_mean",
    "email_amt_zscore",
    "email_time_since_last_tx",
    "email_tx_rate_per_day",
]


def _make_card_uid(df: pd.DataFrame) -> pd.Series:
    """Construct a composite card identifier when card1 is present; NaN otherwise."""
    c1 = df["card1"]
    c2 = df["card2"] if "card2" in df.columns else pd.Series(np.nan, index=df.index)
    a1 = df["addr1"] if "addr1" in df.columns else pd.Series(np.nan, index=df.index)
    uid = (
        c1.fillna(-1).astype("int64").astype(str)
        + "_"
        + c2.fillna(-1).astype("int64").astype(str)
        + "_"
        + a1.fillna(-1).astype("int64").astype(str)
    )
    uid = uid.where(c1.notna(), other=np.nan)
    return uid


def _compute_strictly_prior_entity_stats(
    df_sorted: pd.DataFrame,
    entity_series: pd.Series,
    prefix: str,
) -> pd.DataFrame:
    """
    Compute causal expanding statistics for an entity using ONLY rows with
    strictly earlier TransactionDT (< current row TransactionDT).
    df_sorted MUST already be sorted by (TransactionDT, TransactionID).
    """
    n = len(df_sorted)
    out = pd.DataFrame(
        {
            f"{prefix}_prior_tx_count": np.zeros(n, dtype=np.float32),
            f"{prefix}_prior_amt_mean": np.full(n, np.nan, dtype=np.float32),
            f"{prefix}_prior_amt_std": np.full(n, np.nan, dtype=np.float32),
            f"{prefix}_amt_to_prior_mean": np.full(n, np.nan, dtype=np.float32),
            f"{prefix}_amt_diff_prior_mean": np.full(n, np.nan, dtype=np.float32),
            f"{prefix}_amt_zscore": np.full(n, np.nan, dtype=np.float32),
            f"{prefix}_time_since_last_tx": np.full(n, np.nan, dtype=np.float32),
            f"{prefix}_tx_rate_per_day": np.zeros(n, dtype=np.float32),
        },
        index=df_sorted.index,
    )

    valid_mask = entity_series.notna()
    if not valid_mask.any():
        return out

    work = pd.DataFrame(
        {
            "_entity": entity_series[valid_mask].values,
            "TransactionDT": df_sorted.loc[valid_mask, "TransactionDT"].astype(np.int64).values,
            "TransactionAmt": df_sorted.loc[valid_mask, "TransactionAmt"].astype(np.float64).values,
            "_orig_idx": df_sorted.index[valid_mask].values,
        }
    )
    work["_amt_sq"] = work["TransactionAmt"] ** 2

    # Aggregate at (entity, TransactionDT) granularity so same-timestamp rows never see each other
    grp = (
        work.groupby(["_entity", "TransactionDT"], sort=True, as_index=False)
        .agg(_cnt=("TransactionAmt", "size"), _sum=("TransactionAmt", "sum"), _sq=("_amt_sq", "sum"))
    )

    ent_grp = grp.groupby("_entity", sort=False)
    cum_cnt = ent_grp["_cnt"].cumsum() - grp["_cnt"]
    cum_sum = ent_grp["_sum"].cumsum() - grp["_sum"]
    cum_sq = ent_grp["_sq"].cumsum() - grp["_sq"]
    prev_dt = ent_grp["TransactionDT"].shift(1)
    first_dt = ent_grp["TransactionDT"].transform("first")

    grp["_prior_cnt"] = cum_cnt.astype(np.float64)
    has_prior = grp["_prior_cnt"] > 0

    prior_mean = np.where(has_prior, cum_sum / np.maximum(grp["_prior_cnt"], 1.0), np.nan)
    var = np.where(
        grp["_prior_cnt"] >= 2,
        np.maximum(0.0, (cum_sq / np.maximum(grp["_prior_cnt"], 1.0)) - (prior_mean**2)),
        np.nan,
    )
    prior_std = np.sqrt(var)

    grp["_prior_mean"] = prior_mean
    grp["_prior_std"] = prior_std
    grp["_time_since_last"] = np.where(has_prior, grp["TransactionDT"] - prev_dt, np.nan)
    span_days = np.maximum(0.0, (grp["TransactionDT"] - first_dt) / 86400.0) + 1.0
    grp["_tx_rate_per_day"] = np.where(has_prior, grp["_prior_cnt"] / span_days, 0.0)

    merged = work[["_entity", "TransactionDT", "_orig_idx", "TransactionAmt"]].merge(
        grp[
            [
                "_entity",
                "TransactionDT",
                "_prior_cnt",
                "_prior_mean",
                "_prior_std",
                "_time_since_last",
                "_tx_rate_per_day",
            ]
        ],
        on=["_entity", "TransactionDT"],
        how="left",
    )

    idx = merged["_orig_idx"].values
    amt = merged["TransactionAmt"].values
    p_cnt = merged["_prior_cnt"].values
    p_mean = merged["_prior_mean"].values
    p_std = merged["_prior_std"].values

    out.loc[idx, f"{prefix}_prior_tx_count"] = p_cnt.astype(np.float32)
    out.loc[idx, f"{prefix}_prior_amt_mean"] = p_mean.astype(np.float32)
    out.loc[idx, f"{prefix}_prior_amt_std"] = p_std.astype(np.float32)
    out.loc[idx, f"{prefix}_amt_to_prior_mean"] = np.where(
        np.isfinite(p_mean), amt / (p_mean + 1.0), np.nan
    ).astype(np.float32)
    out.loc[idx, f"{prefix}_amt_diff_prior_mean"] = np.where(
        np.isfinite(p_mean), amt - p_mean, np.nan
    ).astype(np.float32)
    out.loc[idx, f"{prefix}_amt_zscore"] = np.where(
        np.isfinite(p_std), (amt - p_mean) / (p_std + 1.0), np.nan
    ).astype(np.float32)
    out.loc[idx, f"{prefix}_time_since_last_tx"] = merged["_time_since_last"].values.astype(np.float32)
    out.loc[idx, f"{prefix}_tx_rate_per_day"] = merged["_tx_rate_per_day"].values.astype(np.float32)

    return out


def _compute_card1_window_velocity(df_sorted: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 1h (3600s) and 24h (86400s) strictly-prior transaction velocity
    for card1 using binary search (strictly TransactionDT < current TransactionDT).
    """
    n = len(df_sorted)
    cnt_1h = np.zeros(n, dtype=np.float32)
    cnt_24h = np.zeros(n, dtype=np.float32)
    amt_24h = np.zeros(n, dtype=np.float32)
    amt_to_24h = np.full(n, np.nan, dtype=np.float32)

    valid = df_sorted["card1"].notna().to_numpy()
    if valid.any():
        pos_df = pd.DataFrame(
            {
                "pos": np.flatnonzero(valid),
                "card1": df_sorted["card1"].to_numpy()[valid],
                "dt": df_sorted["TransactionDT"].to_numpy(dtype=np.int64)[valid],
                "amt": df_sorted["TransactionAmt"].to_numpy(dtype=np.float64)[valid],
            }
        )
        # pos_df is already sorted by dt globally because df_sorted is sorted
        for _, grp in pos_df.groupby("card1", sort=False):
            positions = grp["pos"].to_numpy()
            dt = grp["dt"].to_numpy()
            amt = grp["amt"].to_numpy()

            prefix_amt = np.empty(len(amt) + 1, dtype=np.float64)
            prefix_amt[0] = 0.0
            np.cumsum(amt, out=prefix_amt[1:])

            # side='left' ensures strictly dt[j] < dt[i]
            right = np.searchsorted(dt, dt, side="left")
            left_1h = np.searchsorted(dt, dt - 3600, side="left")
            left_24h = np.searchsorted(dt, dt - 86400, side="left")

            c1h = (right - left_1h).astype(np.float32)
            c24h = (right - left_24h).astype(np.float32)
            s24h = (prefix_amt[right] - prefix_amt[left_24h]).astype(np.float32)

            cnt_1h[positions] = c1h
            cnt_24h[positions] = c24h
            amt_24h[positions] = s24h
            has_24h = c24h > 0
            mean_24h = np.where(has_24h, s24h / np.maximum(c24h, 1.0), np.nan)
            amt_to_24h[positions] = np.where(
                has_24h, amt.astype(np.float32) / (mean_24h + 1.0), np.nan
            ).astype(np.float32)

    return pd.DataFrame(
        {
            "card1_tx_count_1h": cnt_1h,
            "card1_tx_count_24h": cnt_24h,
            "card1_amt_sum_24h": amt_24h,
            "card1_amt_to_24h_mean": amt_to_24h,
        },
        index=df_sorted.index,
    )


def compute_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add row-local and strictly-causal historical engineered features.
    Guaranteed: every aggregate feature at row i depends ONLY on rows j
    with TransactionDT[j] < TransactionDT[i].
    """
    orig_index = df.index
    sort_cols = ["TransactionDT", "TransactionID"] if "TransactionID" in df.columns else ["TransactionDT"]
    df_sorted = df.sort_values(sort_cols, kind="mergesort").copy()

    dt = df_sorted["TransactionDT"].astype(np.int64)
    amt = df_sorted["TransactionAmt"].astype(np.float32)

    p_email = df_sorted["P_emaildomain"] if "P_emaildomain" in df_sorted.columns else pd.Series(np.nan, index=df_sorted.index)
    r_email = df_sorted["R_emaildomain"] if "R_emaildomain" in df_sorted.columns else pd.Series(np.nan, index=df_sorted.index)
    has_id = df_sorted["id_01"].notna().astype(np.float32) if "id_01" in df_sorted.columns else np.zeros(len(df_sorted), dtype=np.float32)

    local_feats = pd.DataFrame(
        {
            "tx_hour": ((dt // 3600) % 24).astype(np.float32),
            "tx_dow": ((dt // 86400) % 7).astype(np.float32),
            "tx_amt_log": np.log1p(np.maximum(amt, 0.0)).astype(np.float32),
            "tx_amt_decimal": (amt - np.floor(amt)).astype(np.float32),
            "email_domain_match": ((p_email.notna()) & (r_email.notna()) & (p_email == r_email)).astype(np.float32),
            "has_identity": has_id,
        },
        index=df_sorted.index,
    )

    card_uid = _make_card_uid(df_sorted)
    card1_stats = _compute_strictly_prior_entity_stats(df_sorted, df_sorted["card1"], "card1")
    card_uid_stats = _compute_strictly_prior_entity_stats(df_sorted, card_uid, "card_uid")
    email_stats = _compute_strictly_prior_entity_stats(df_sorted, p_email, "email")
    vel_stats = _compute_card1_window_velocity(df_sorted)

    eng_df = pd.concat([local_feats, card1_stats, vel_stats, card_uid_stats, email_stats], axis=1)
    out = pd.concat([df_sorted, eng_df], axis=1)
    out = out.loc[orig_index]
    return out


@dataclass
class FraudPreprocessor:
    """
    Fits imputers, frequency/ordinal categorical encoders, and scalers on
    the training split ONLY. Supports ablations (with/without engineered features).
    """

    drop_high_missing_thresh: float = 0.90
    max_categories: int = 100
    kept_raw_cols_: list[str] = field(default_factory=list)
    cat_cols_: list[str] = field(default_factory=list)
    num_cols_: list[str] = field(default_factory=list)
    cat_mappings_: dict[str, dict[str, int]] = field(default_factory=dict)
    cat_freqs_: dict[str, dict[str, float]] = field(default_factory=dict)
    num_medians_: dict[str, float] = field(default_factory=dict)
    scaler_mean_: dict[str, float] = field(default_factory=dict)
    scaler_std_: dict[str, float] = field(default_factory=dict)
    feature_names_with_eng_: list[str] = field(default_factory=list)
    feature_names_no_eng_: list[str] = field(default_factory=list)

    EXCLUDED_COLS = {"TransactionID", "TransactionDT", "isFraud"}

    def fit(self, train_df: pd.DataFrame) -> "FraudPreprocessor":
        """Fit all feature statistics on train_df ONLY."""
        n_train = len(train_df)
        missing_rates = train_df.isna().mean()

        candidate_cols = [c for c in train_df.columns if c not in self.EXCLUDED_COLS]
        # Always keep engineered features; filter raw columns by missing threshold
        self.kept_raw_cols_ = [
            c
            for c in candidate_cols
            if (c in ENGINEERED_FEATURE_NAMES) or (missing_rates[c] <= self.drop_high_missing_thresh)
        ]

        self.cat_cols_ = []
        self.num_cols_ = []
        for c in self.kept_raw_cols_:
            if pd.api.types.is_numeric_dtype(train_df[c].dtype):
                self.num_cols_.append(c)
            else:
                self.cat_cols_.append(c)

        # Categorical frequency + ordinal encoding fit on train only
        self.cat_mappings_ = {}
        self.cat_freqs_ = {}
        for c in self.cat_cols_:
            s = train_df[c].astype("object").fillna("__MISSING__").astype(str)
            vc = s.value_counts()
            top_cats = vc.head(self.max_categories).index.tolist()
            self.cat_mappings_[c] = {cat: idx + 1 for idx, cat in enumerate(top_cats)}
            self.cat_freqs_[c] = (vc / float(n_train)).to_dict()

        # Numeric medians and scaling stats fit on train only
        self.num_medians_ = {}
        self.scaler_mean_ = {}
        self.scaler_std_ = {}
        for c in self.num_cols_:
            vals = train_df[c].to_numpy(dtype=np.float64)
            finite_vals = vals[np.isfinite(vals)]
            med = float(np.median(finite_vals)) if len(finite_vals) > 0 else 0.0
            self.num_medians_[c] = med
            filled = np.where(np.isfinite(vals), vals, med)
            mean = float(np.mean(filled))
            std = float(np.std(filled))
            self.scaler_mean_[c] = mean
            self.scaler_std_[c] = std if std > 1e-6 else 1.0

        # Also store scaler stats for encoded categorical columns
        for c in self.cat_cols_:
            s = train_df[c].astype("object").fillna("__MISSING__").astype(str)
            code_arr = s.map(self.cat_mappings_[c]).fillna(0).to_numpy(dtype=np.float64)
            freq_arr = s.map(self.cat_freqs_[c]).fillna(0.0).to_numpy(dtype=np.float64)
            for name, arr in [(f"{c}_ord", code_arr), (f"{c}_freq", freq_arr)]:
                self.scaler_mean_[name] = float(np.mean(arr))
                std = float(np.std(arr))
                self.scaler_std_[name] = std if std > 1e-6 else 1.0

        all_features: list[str] = list(self.num_cols_)
        for c in self.cat_cols_:
            all_features.append(f"{c}_ord")
            all_features.append(f"{c}_freq")

        self.feature_names_with_eng_ = all_features
        eng_set = set(ENGINEERED_FEATURE_NAMES)
        self.feature_names_no_eng_ = [f for f in all_features if f not in eng_set]
        logger.info(
            "FraudPreprocessor fit on %d rows: %d total features (%d without engineered)",
            n_train,
            len(self.feature_names_with_eng_),
            len(self.feature_names_no_eng_),
        )
        return self

    def transform(
        self,
        df: pd.DataFrame,
        use_engineered: bool = True,
        scale: bool = False,
    ) -> np.ndarray:
        """Transform DataFrame into float32 numpy matrix using train-fitted statistics."""
        target_cols = self.feature_names_with_eng_ if use_engineered else self.feature_names_no_eng_
        n = len(df)
        mat = np.empty((n, len(target_cols)), dtype=np.float32)

        eng_set = set(ENGINEERED_FEATURE_NAMES)
        num_set = set(self.num_cols_)

        # Precompute encoded cat columns only if needed
        cat_cache: dict[str, np.ndarray] = {}
        for c in self.cat_cols_:
            if f"{c}_ord" in target_cols or f"{c}_freq" in target_cols:
                if c in df.columns:
                    s = df[c].astype("object").fillna("__MISSING__").astype(str)
                    cat_cache[f"{c}_ord"] = s.map(self.cat_mappings_[c]).fillna(0).to_numpy(dtype=np.float32)
                    cat_cache[f"{c}_freq"] = s.map(self.cat_freqs_[c]).fillna(0.0).to_numpy(dtype=np.float32)
                else:
                    cat_cache[f"{c}_ord"] = np.zeros(n, dtype=np.float32)
                    cat_cache[f"{c}_freq"] = np.zeros(n, dtype=np.float32)

        for j, col in enumerate(target_cols):
            if col in num_set:
                med = np.float32(self.num_medians_[col])
                if col in df.columns:
                    arr = df[col].to_numpy(dtype=np.float32, copy=True)
                    bad = ~np.isfinite(arr)
                    if bad.any():
                        arr[bad] = med
                else:
                    arr = np.full(n, med, dtype=np.float32)
            else:
                arr = cat_cache[col]

            if scale:
                mean = np.float32(self.scaler_mean_[col])
                std = np.float32(self.scaler_std_[col])
                arr = (arr - mean) / std

            mat[:, j] = arr

        return mat

    def get_feature_names(self, use_engineered: bool = True) -> list[str]:
        return list(self.feature_names_with_eng_ if use_engineered else self.feature_names_no_eng_)


def build_causal_splits_and_save(
    processed_dir: str | Path,
    drop_high_missing_thresh: float = 0.90,
    max_categories: int = 100,
) -> tuple[FraudPreprocessor, dict[str, Any]]:
    """
    Load train/val/test raw parquet splits, concatenate strictly in chronological
    order to compute causal historical features (where val/test may only look at
    strictly earlier TransactionDT), split back by exact original row counts,
    fit FraudPreprocessor on train ONLY, and save enriched parquet files.
    """
    pdir = Path(processed_dir)
    train_df = pd.read_parquet(pdir / "train.parquet")
    val_df = pd.read_parquet(pdir / "val.parquet")
    test_df = pd.read_parquet(pdir / "test.parquet")

    n_tr, n_va, n_te = len(train_df), len(val_df), len(test_df)
    assert train_df["TransactionDT"].max() < val_df["TransactionDT"].min()
    assert val_df["TransactionDT"].max() < test_df["TransactionDT"].min()

    full_df = pd.concat([train_df, val_df, test_df], axis=0, ignore_index=True)
    del train_df, val_df, test_df
    gc.collect()

    full_eng = compute_causal_features(full_df)
    del full_df
    gc.collect()

    train_eng = full_eng.iloc[:n_tr].copy()
    val_eng = full_eng.iloc[n_tr : n_tr + n_va].copy()
    test_eng = full_eng.iloc[n_tr + n_va :].copy()
    del full_eng
    gc.collect()

    prep = FraudPreprocessor(
        drop_high_missing_thresh=drop_high_missing_thresh,
        max_categories=max_categories,
    ).fit(train_eng)

    train_eng.to_parquet(pdir / "train_features.parquet", index=False)
    val_eng.to_parquet(pdir / "val_features.parquet", index=False)
    test_eng.to_parquet(pdir / "test_features.parquet", index=False)

    meta = {
        "train_rows": n_tr,
        "val_rows": n_va,
        "test_rows": n_te,
        "n_features_with_eng": len(prep.feature_names_with_eng_),
        "n_features_no_eng": len(prep.feature_names_no_eng_),
        "engineered_features": ENGINEERED_FEATURE_NAMES,
    }
    return prep, meta
