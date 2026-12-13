"""Stacked LightGBM classifier (M6-B) combining past, E2, and M6-A OOF features (Track 4)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tsum.models.m5_lgbm import _train_and_predict_lgbm, sample_train_fit_rows
from tsum.schema import E2_FEATURE_COLS, PAST_FEATURE_COLS

__all__ = ["sample_train_fit_rows", "train_and_predict_m6b"]


def train_and_predict_m6b(
    fit_df: pd.DataFrame,
    labels_fit_csv: Path,
    hardneg_fit_csv: Path,
    dev_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    out_dir: Path,
    *,
    include_m6a_oof: bool = True,
    neg_ratio: int = 20,
    seed: int = 0,
) -> dict[str, Path]:
    """Train M6-B LightGBM on past + E2 features (+ `m6a_prob` when `include_m6a_oof=True`)."""
    feature_cols = [*PAST_FEATURE_COLS, *E2_FEATURE_COLS]
    if include_m6a_oof:
        for name, df in (("fit_df", fit_df), ("dev_df", dev_df), ("val_df", val_df)):
            if df is not None and "m6a_prob" not in df.columns:
                raise ValueError(f"{name} is missing required column 'm6a_prob' when include_m6a_oof=True")
        feature_cols.append("m6a_prob")

    return _train_and_predict_lgbm(
        fit_df,
        labels_fit_csv,
        hardneg_fit_csv,
        dev_df,
        val_df,
        out_dir,
        feature_cols,
        neg_ratio=neg_ratio,
        seed=seed,
    )
