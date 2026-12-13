"""Past-only LightGBM baseline (M5) and shared stratified fit-row sampler (Track 4)."""
from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from tsum.schema import KEY_COLS, LABEL_FRAMES, PAST_FEATURE_COLS, validate_dataframe

_INT_WITH_ZERO_DECIMALS = re.compile(r"^(-?\d+)(?:\.0+)?$")


def normalize_id(value: Any) -> str:
    """Normalize integer-like float strings ('5.0' -> '5') while keeping UUIDs/zero-pads intact."""
    s = "" if value is None else str(value).strip()
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    return m.group(1) if m else s


def _normalize_series(series: pd.Series) -> pd.Series:
    uniq = pd.unique(series)
    mapping = {u: ("" if pd.isna(u) else normalize_id(u)) for u in uniq}
    return series.map(mapping)


def _load_fit_label_maps(
    labels_csv: Path,
    hardneg_csv: Path | None,
) -> tuple[
    set[tuple[str, str]],
    dict[tuple[str, str], list[tuple[int, int]]],
    dict[tuple[str, str], list[tuple[int, int]]],
]:
    lbl = pd.read_csv(labels_csv, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(lbl, ("seq_id", "track_id", "event_type", "t_cross_idx"), "labels_csv")
    lbl = lbl.assign(
        seq_id=_normalize_series(lbl["seq_id"]),
        track_id=_normalize_series(lbl["track_id"]),
        event_type=lbl["event_type"].astype(str).str.strip(),
        t_cross_idx=pd.to_numeric(lbl["t_cross_idx"], errors="coerce"),
    )

    ambig_keys: set[tuple[str, str]] = set()
    pos_map: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for row in lbl.itertuples(index=False):
        key = (row.seq_id, row.track_id)
        if row.event_type == "cut_in_ambiguous":
            ambig_keys.add(key)
        elif row.event_type == "cut_in" and pd.notna(row.t_cross_idx):
            t_cross = int(row.t_cross_idx)
            pos_map.setdefault(key, []).append((t_cross - LABEL_FRAMES, t_cross))

    hn_map: dict[tuple[str, str], list[tuple[int, int]]] = {}
    if hardneg_csv is not None and Path(hardneg_csv).is_file():
        hn = pd.read_csv(hardneg_csv, dtype={"seq_id": str, "track_id": str})
        validate_dataframe(hn, ("seq_id", "track_id", "t_cross_idx"), "hardneg_csv")
        hn = hn.assign(
            seq_id=_normalize_series(hn["seq_id"]),
            track_id=_normalize_series(hn["track_id"]),
            t_cross_idx=pd.to_numeric(hn["t_cross_idx"], errors="coerce"),
        )
        for row in hn.itertuples(index=False):
            if pd.notna(row.t_cross_idx):
                t_cross = int(row.t_cross_idx)
                hn_map.setdefault((row.seq_id, row.track_id), []).append((t_cross - LABEL_FRAMES, t_cross))

    return ambig_keys, pos_map, hn_map


def sample_train_fit_rows(
    fit_df: pd.DataFrame,
    labels_csv: Path,
    hardneg_csv: Path,
    neg_ratio: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """Sample training rows from `fit_df`, excluding ambiguous tracks and keeping 100% positives and hard negatives."""
    validate_dataframe(fit_df, KEY_COLS, "fit_df")
    if int(neg_ratio) < 0:
        raise ValueError(f"neg_ratio must be >= 0, got {neg_ratio}")

    ambig_keys, pos_map, hn_map = _load_fit_label_maps(Path(labels_csv), Path(hardneg_csv) if hardneg_csv else None)
    seq_norm = _normalize_series(fit_df["seq_id"])
    trk_norm = _normalize_series(fit_df["track_id"])
    seq_vals = seq_norm.to_numpy()
    trk_vals = trk_norm.to_numpy()
    ts_vals = pd.to_numeric(fit_df["timestep"], errors="raise").to_numpy(dtype=np.int64)

    n = len(fit_df)
    is_ambig = np.zeros(n, dtype=bool)
    is_pos = np.zeros(n, dtype=bool)
    is_hn = np.zeros(n, dtype=bool)

    all_keys = ambig_keys | set(pos_map) | set(hn_map)
    if all_keys:
        rel_seqs = {s for s, _ in all_keys}
        rel_trks = {t for _, t in all_keys}
        cand_mask = seq_norm.isin(rel_seqs).to_numpy() & trk_norm.isin(rel_trks).to_numpy()
        for i in np.flatnonzero(cand_mask):
            key = (seq_vals[i], trk_vals[i])
            if key in ambig_keys:
                is_ambig[i] = True
                continue
            t = int(ts_vals[i])
            if any(lo <= t <= hi for lo, hi in pos_map.get(key, ())):
                is_pos[i] = True
            elif any(lo <= t <= hi for lo, hi in hn_map.get(key, ())):
                is_hn[i] = True

    keep_mask = (~is_ambig) & (is_pos | is_hn)
    rem_idx = np.flatnonzero((~is_ambig) & (~is_pos) & (~is_hn))
    n_pos = int((is_pos & ~is_ambig).sum())
    target_rem = int(neg_ratio) * n_pos

    if target_rem >= len(rem_idx):
        chosen_rem = rem_idx
    elif target_rem <= 0:
        chosen_rem = np.empty(0, dtype=np.int64)
    else:
        rng = np.random.default_rng(int(seed))
        if "kappa_ego" in fit_df.columns:
            kappa = pd.to_numeric(fit_df["kappa_ego"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            is_curve = (np.abs(kappa[rem_idx]) >= 0.002).astype(np.int64)
            strata = pd.factorize(pd.MultiIndex.from_arrays([seq_vals[rem_idx], is_curve]), sort=False)[0]
        else:
            strata = pd.factorize(seq_vals[rem_idx], sort=False)[0]
        n_strata = int(strata.max()) + 1
        counts = np.bincount(strata, minlength=n_strata)
        exact = counts * (target_rem / len(rem_idx))
        take = np.floor(exact).astype(np.int64)
        shortfall = target_rem - int(take.sum())
        if shortfall > 0:
            frac = exact - take
            avail = np.flatnonzero((counts - take) > 0)
            weights = np.where(frac[avail] > 0, frac[avail], 1e-12)
            weights /= weights.sum()
            bonus = rng.choice(avail, size=shortfall, replace=False, p=weights)
            take[bonus] += 1
        order = np.argsort(strata, kind="mergesort")
        sorted_rem = rem_idx[order]
        offsets = np.cumsum(counts)
        starts = np.empty(n_strata, dtype=np.int64)
        starts[0] = 0
        starts[1:] = offsets[:-1]
        parts = [
            rng.choice(sorted_rem[starts[s] : offsets[s]], size=int(take[s]), replace=False)
            for s in np.flatnonzero(take > 0)
        ]
        chosen_rem = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    selected = np.sort(np.concatenate([np.flatnonzero(keep_mask), chosen_rem]))
    out = fit_df.iloc[selected].copy()
    out["y"] = is_pos[selected].astype(np.int64)
    return out.reset_index(drop=True)


def _assert_disjoint_fit_dev(fit_df: pd.DataFrame, dev_df: pd.DataFrame) -> None:
    fit_seqs = set(_normalize_series(fit_df["seq_id"]))
    dev_seqs = set(_normalize_series(dev_df["seq_id"]))
    overlap = fit_seqs & dev_seqs
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"fit_df and dev_df seq_id must be disjoint (scenario leakage): {sample}")


def _train_and_predict_lgbm(
    fit_df: pd.DataFrame,
    labels_fit_csv: Path,
    hardneg_fit_csv: Path,
    dev_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    out_dir: Path,
    feature_cols: list[str],
    *,
    neg_ratio: int = 20,
    seed: int = 0,
) -> dict[str, Path]:
    req = [*KEY_COLS, *feature_cols]
    validate_dataframe(fit_df, req, "fit_df")
    validate_dataframe(dev_df, req, "dev_df")
    if val_df is not None:
        validate_dataframe(val_df, req, "val_df")
    _assert_disjoint_fit_dev(fit_df, dev_df)

    train_rows = sample_train_fit_rows(fit_df, labels_fit_csv, hardneg_fit_csv, neg_ratio=neg_ratio, seed=seed)
    y_train = train_rows["y"].to_numpy(dtype=np.int32)
    if np.unique(y_train).size < 2:
        raise ValueError("Training split must contain both positive and negative rows")
    X_train = train_rows[feature_cols].to_numpy(dtype=np.float32)

    import lightgbm as lgb

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=min(20, max(2, len(X_train) // 10)),
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=int(seed),
        n_jobs=min(8, os.cpu_count() or 1),
        verbosity=-1,
    )
    clf.fit(X_train, y_train)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.txt"
    clf.booster_.save_model(str(model_path))

    def _predict_to_parquet(df: pd.DataFrame, dest: Path) -> Path:
        probs = np.clip(clf.predict_proba(df[feature_cols].to_numpy(dtype=np.float32))[:, 1].astype(np.float64), 0.0, 1.0)
        pred_df = df[list(KEY_COLS)].copy()
        pred_df["prob"] = probs
        pred_df.to_parquet(dest, index=False)
        return dest

    result: dict[str, Path] = {
        "pred_dev": _predict_to_parquet(dev_df, out_dir / "pred_dev.parquet"),
        "model": model_path,
    }
    if val_df is not None:
        result["pred_val"] = _predict_to_parquet(val_df, out_dir / "pred_val.parquet")
    return result


def train_and_predict_m5(
    fit_df: pd.DataFrame,
    labels_fit_csv: Path,
    hardneg_fit_csv: Path,
    dev_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    out_dir: Path,
    *,
    neg_ratio: int = 20,
    seed: int = 0,
) -> dict[str, Path]:
    """Train M5 LightGBM strictly on `PAST_FEATURE_COLS` and predict on `dev_df` (and optional `val_df`)."""
    return _train_and_predict_lgbm(
        fit_df,
        labels_fit_csv,
        hardneg_fit_csv,
        dev_df,
        val_df,
        out_dir,
        list(PAST_FEATURE_COLS),
        neg_ratio=neg_ratio,
        seed=seed,
    )
