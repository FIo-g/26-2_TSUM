"""Map-free M6-v2 training, independent train-dev tuning/lock, and stationary-vehicle FP audit (Track 4)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from tsum.eval.operating_point import (
    _frame_labels_for_non_excluded,
    _pick_operating_points,
    fit_platt_calibrator,
)
from tsum.eval.pr_curve import (
    _load_sehyun_ground_truth,
    _pack_non_excluded_rows,
    compute_episode_pr_curve,
)
from tsum.eval.temporal_smooth import apply_causal_ema
from tsum.models.m5_lgbm import (
    _assert_disjoint_fit_dev,
    _load_fit_label_maps,
    _normalize_series,
)
from tsum.schema import (
    CURVE_DEG,
    CURVE_STEPS,
    E2_FEATURE_COLS,
    KEY_COLS,
    PAST_V2_FEATURE_COLS,
    PRED_COLS,
    validate_dataframe,
    validate_dev_selection_lock_v2,
)

STATIONARY_SPEED_MPS: float = 0.5
CURVE_KAPPA_THRESH: float = 0.002
DEFAULT_MIN_LEAD_MEAN_S: float = 1.35
DEFAULT_EMA_ALPHAS: tuple[float, ...] = (1.0, 0.6, 0.4)
DEFAULT_REGIMES: tuple[str, ...] = ("A", "B")
DEFAULT_NUM_LEAVES: tuple[int, ...] = (31, 63)


def _curve_flag(df: pd.DataFrame) -> np.ndarray:
    k10 = (
        pd.to_numeric(df["kappa_ego"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "kappa_ego" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )
    k20 = (
        pd.to_numeric(df["kappa_ego_20"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "kappa_ego_20" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )
    return (np.abs(k10) >= CURVE_KAPPA_THRESH) | (np.abs(k20) >= CURVE_KAPPA_THRESH)


def _stationary_flag(df: pd.DataFrame, speed_thresh_mps: float = STATIONARY_SPEED_MPS) -> np.ndarray:
    if "v_abs_10" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    v = pd.to_numeric(df["v_abs_10"], errors="coerce").fillna(99.0).to_numpy(dtype=np.float64)
    return v < float(speed_thresh_mps)


def sample_train_fit_rows_v2(
    fit_df: pd.DataFrame,
    labels_csv: Path,
    hardneg_csv: Path | None,
    *,
    regime: str = "A",
    seed: int = 0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Sample `fit_df` with `(seq_id, is_curve, is_stationary)` stratification and Regime A/B weights."""
    if regime not in {"A", "B"}:
        raise ValueError(f"regime must be 'A' or 'B', got {regime!r}")
    validate_dataframe(fit_df, KEY_COLS, "fit_df")

    neg_ratio = 20 if regime == "A" else 30
    ambig_keys, pos_map, hn_map = _load_fit_label_maps(
        Path(labels_csv), Path(hardneg_csv) if hardneg_csv else None
    )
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

    is_curve_all = _curve_flag(fit_df)
    is_stat_all = _stationary_flag(fit_df)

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
        strata = pd.factorize(
            pd.MultiIndex.from_arrays([
                seq_vals[rem_idx],
                is_curve_all[rem_idx].astype(np.int64),
                is_stat_all[rem_idx].astype(np.int64),
            ]),
            sort=False,
        )[0]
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
    out = fit_df.iloc[selected].copy().reset_index(drop=True)
    y_sel = is_pos[selected].astype(np.int64)
    out["y"] = y_sel

    sw = np.ones(len(selected), dtype=np.float64)
    if regime == "B":
        c_sel = is_curve_all[selected]
        hn_sel = is_hn[selected]
        st_sel = is_stat_all[selected]
        # Curve positives and curve hard negatives -> 2.0
        sw[c_sel & ((y_sel == 1) | hn_sel)] = 2.0
        # Curve ordinary negatives and stationary negatives -> 1.5
        sw[(y_sel == 0) & (~hn_sel) & (c_sel | st_sel)] = 1.5

    return out, sw


def train_lgbm_v2_3seed(
    fit_df: pd.DataFrame,
    labels_fit_csv: Path,
    hardneg_fit_csv: Path | None,
    dev_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    feature_cols: list[str],
    out_dir: Path,
    *,
    regime: str = "A",
    num_leaves: int = 31,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Train 3-seed LightGBM ensemble with internal scenario-disjoint early stopping."""
    req = [*KEY_COLS, *feature_cols]
    validate_dataframe(fit_df, req, "fit_df")
    validate_dataframe(dev_df, req, "dev_df")
    if val_df is not None:
        validate_dataframe(val_df, req, "val_df")
    _assert_disjoint_fit_dev(fit_df, dev_df)

    import lightgbm as lgb

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X_dev = dev_df[feature_cols].to_numpy(dtype=np.float32)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32) if val_df is not None else None

    dev_preds = np.zeros(len(dev_df), dtype=np.float64)
    val_preds = np.zeros(len(val_df), dtype=np.float64) if val_df is not None else None
    model_paths: list[Path] = []
    best_iters: list[int] = []

    for seed in seeds:
        train_rows, sw = sample_train_fit_rows_v2(
            fit_df, labels_fit_csv, hardneg_fit_csv, regime=regime, seed=int(seed)
        )
        y_all = train_rows["y"].to_numpy(dtype=np.int32)
        if np.unique(y_all).size < 2:
            raise ValueError("Training split must contain both positive and negative rows")
        X_all = train_rows[feature_cols].to_numpy(dtype=np.float32)

        # Scenario-disjoint 80/20 internal early-stopping split
        uniq_seqs = pd.unique(_normalize_series(train_rows["seq_id"]))
        rng = np.random.default_rng(10_000 + int(seed))
        perm = rng.permutation(len(uniq_seqs))
        n_es = max(1, int(round(0.2 * len(uniq_seqs)))) if len(uniq_seqs) >= 5 else 0
        use_es = False
        if n_es > 0:
            es_seqs = set(uniq_seqs[perm[:n_es]].tolist())
            is_es = _normalize_series(train_rows["seq_id"]).isin(es_seqs).to_numpy()
            if np.unique(y_all[~is_es]).size == 2 and np.unique(y_all[is_es]).size == 2:
                use_es = True

        min_child = min(50, max(2, len(X_all) // 20))
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1000 if use_es else 300,
            learning_rate=0.05,
            num_leaves=int(num_leaves),
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=int(seed),
            n_jobs=min(8, os.cpu_count() or 1),
            verbosity=-1,
        )
        if use_es:
            clf.fit(
                X_all[~is_es],
                y_all[~is_es],
                sample_weight=sw[~is_es],
                eval_set=[(X_all[is_es], y_all[is_es])],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            best_iters.append(int(clf.best_iteration_ or clf.n_estimators))
        else:
            clf.fit(X_all, y_all, sample_weight=sw)
            best_iters.append(int(clf.n_estimators))

        mp = out_dir / f"model_s{seed}.txt"
        clf.booster_.save_model(str(mp))
        model_paths.append(mp)

        dev_preds += np.clip(clf.predict_proba(X_dev)[:, 1].astype(np.float64), 0.0, 1.0)
        if val_preds is not None and X_val is not None:
            val_preds += np.clip(clf.predict_proba(X_val)[:, 1].astype(np.float64), 0.0, 1.0)

    n_s = max(len(seeds), 1)
    dev_preds /= n_s
    pred_dev_df = dev_df[list(KEY_COLS)].copy()
    pred_dev_df["prob"] = dev_preds
    pred_dev_path = out_dir / "pred_dev_raw.parquet"
    pred_dev_df.to_parquet(pred_dev_path, index=False)

    pred_val_path: Path | None = None
    if val_df is not None and val_preds is not None:
        val_preds /= n_s
        pred_val_df = val_df[list(KEY_COLS)].copy()
        pred_val_df["prob"] = val_preds
        pred_val_path = out_dir / "pred_val_raw.parquet"
        pred_val_df.to_parquet(pred_val_path, index=False)

    return {
        "pred_dev": pred_dev_path,
        "pred_val": pred_val_path,
        "models": model_paths,
        "best_iters": best_iters,
    }


def select_best_ema_alpha(
    candidates: list[dict[str, Any]],
    *,
    min_lead_mean: float = DEFAULT_MIN_LEAD_MEAN_S,
    pr_tol: float = 1e-4,
) -> dict[str, Any]:
    """Select best candidate honoring hard `lead_mean >= min_lead_mean` floor (alpha=1.0 fallback)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")

    def _lead(c: dict[str, Any]) -> float:
        v = c.get("dev_lead_mean")
        return float(v) if (v is not None and np.isfinite(float(v))) else -1.0

    def _auc(c: dict[str, Any]) -> float:
        v = c.get("dev_pr_auc_env")
        return float(v) if (v is not None and np.isfinite(float(v))) else -1.0

    def _c_auc(c: dict[str, Any]) -> float:
        v = c.get("dev_curve_pr_auc_env")
        return float(v) if (v is not None and np.isfinite(float(v))) else -1.0

    eligible = [c for c in candidates if _lead(c) >= float(min_lead_mean) - 1e-9]
    if not eligible:
        no_smooth = [c for c in candidates if abs(float(c["ema_alpha"]) - 1.0) < 1e-9]
        pool = no_smooth if no_smooth else candidates
    else:
        pool = eligible

    best_auc = max(_auc(c) for c in pool)
    near_best = [c for c in pool if _auc(c) >= best_auc - float(pr_tol)]
    near_best.sort(key=lambda c: (_c_auc(c), _lead(c), _auc(c)), reverse=True)
    return near_best[0]


def _curve_seq_set(shard_path: Path) -> set[str]:
    seq_df = pd.read_parquet(Path(shard_path) / "seq_ids.parquet")
    seq_ids = _normalize_series(seq_df["seq_id"]).to_numpy()
    ego_pose = np.load(Path(shard_path) / "ego_pose.npy", mmap_mode="r")
    heading = np.unwrap(np.asarray(ego_pose[:, :, 2], dtype=np.float64), axis=1)
    if heading.shape[1] <= CURVE_STEPS:
        turn_deg = np.degrees(np.abs(heading[:, -1] - heading[:, 0]))
    else:
        turn_deg = np.degrees(np.abs(heading[:, CURVE_STEPS:] - heading[:, :-CURVE_STEPS]).max(axis=1))
    return set(seq_ids[turn_deg >= CURVE_DEG].tolist())


def tune_and_lock_v2_on_dev(
    fit_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    labels_fit_csv: Path,
    hardneg_fit_csv: Path | None,
    labels_dev_csv: Path,
    exclude_dev_csvs: list[Path],
    hardneg_dev_csv: Path | None,
    dev_shard_path: Path,
    sehyun_dir: Path,
    dev_m3_recall: float,
    v1_m6_dev_pr_auc: float,
    runs_root: Path,
    out_lock_json: Path,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    regimes: tuple[str, ...] = DEFAULT_REGIMES,
    num_leaves_grid: tuple[int, ...] = DEFAULT_NUM_LEAVES,
    ema_alphas: tuple[float, ...] = DEFAULT_EMA_ALPHAS,
    min_lead_mean: float = DEFAULT_MIN_LEAD_MEAN_S,
) -> dict[str, Any]:
    """Independently tune `m5_v2`, `m6b_v2`, and `m6b_v2_no_oof` on `train-dev` and lock JSON."""
    target_high_recall = max(0.80, float(dev_m3_recall))
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    events_dev, excluded_dev, _ = _load_sehyun_ground_truth(
        labels_dev_csv, exclude_dev_csvs, hardneg_dev_csv, sehyun_dir
    )
    curve_seqs = _curve_seq_set(dev_shard_path)
    dev_lbl = pd.read_csv(labels_dev_csv, dtype={"seq_id": str, "track_id": str})
    dev_pairs = pd.concat(
        [
            pd.DataFrame({
                "seq_id": _normalize_series(dev_df["seq_id"]),
                "track_id": _normalize_series(dev_df["track_id"]),
            }),
            pd.DataFrame({
                "seq_id": _normalize_series(dev_lbl["seq_id"]),
                "track_id": _normalize_series(dev_lbl["track_id"]),
            }),
        ],
        ignore_index=True,
    ).drop_duplicates()

    model_specs: dict[str, list[str]] = {
        "m5_v2": list(PAST_V2_FEATURE_COLS),
        "m6b_v2": [*PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS, "m6a_prob"],
        "m6b_v2_no_oof": [*PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS],
    }

    locked_models: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp_str:
        straight_excl = Path(tmp_str) / "dev_straight_excl.csv"
        dev_pairs.loc[~dev_pairs["seq_id"].isin(curve_seqs), ["seq_id", "track_id"]].assign(
            reason="직선장면"
        ).to_csv(straight_excl, index=False)
        curve_excl_list = [*exclude_dev_csvs, straight_excl]

        for m_name, fcols in model_specs.items():
            m_root = runs_root / m_name
            m_root.mkdir(parents=True, exist_ok=True)
            cand_records: list[dict[str, Any]] = []
            cand_artifacts: dict[tuple[str, int], dict[str, Any]] = {}

            for regime in regimes:
                for n_leaves in num_leaves_grid:
                    cfg_dir = m_root / f"reg{regime}_L{n_leaves}"
                    trained = train_lgbm_v2_3seed(
                        fit_df,
                        labels_fit_csv,
                        hardneg_fit_csv,
                        dev_df,
                        val_df,
                        fcols,
                        cfg_dir,
                        regime=regime,
                        num_leaves=n_leaves,
                        seeds=seeds,
                    )
                    cand_artifacts[(regime, n_leaves)] = trained
                    raw_dev_df = pd.read_parquet(trained["pred_dev"])

                    for alpha in ema_alphas:
                        sm_dev = apply_causal_ema(raw_dev_df, alpha=alpha)
                        curve_df, auc_env, _ = compute_episode_pr_curve(
                            labels_dev_csv, sm_dev, exclude_dev_csvs, hardneg_dev_csv, sehyun_dir
                        )
                        hr_row, bal_row = _pick_operating_points(curve_df, target_high_recall)
                        _, c_auc_env, _ = compute_episode_pr_curve(
                            labels_dev_csv, sm_dev, curve_excl_list, hardneg_dev_csv, sehyun_dir
                        )
                        lead_mean = hr_row.get("lead_mean")
                        cand_records.append({
                            "regime": regime,
                            "num_leaves": int(n_leaves),
                            "ema_alpha": float(alpha),
                            "dev_pr_auc_env": float(auc_env),
                            "dev_curve_pr_auc_env": float(c_auc_env) if np.isfinite(c_auc_env) else 0.0,
                            "dev_lead_mean": float(lead_mean) if (lead_mean is not None and np.isfinite(lead_mean)) else 0.0,
                            "thresholds": {
                                "op_high_recall": float(hr_row["threshold"]),
                                "op_balanced": float(bal_row["threshold"]),
                            },
                            "best_iters": trained["best_iters"],
                        })

            best = select_best_ema_alpha(cand_records, min_lead_mean=min_lead_mean)
            win_art = cand_artifacts[(best["regime"], best["num_leaves"])]

            # Save final smoothed dev/val predictions for winner & fit Platt on smoothed dev probs
            sm_dev_win = apply_causal_ema(pd.read_parquet(win_art["pred_dev"]), alpha=best["ema_alpha"])
            sm_dev_win.to_parquet(m_root / "pred_dev.parquet", index=False)
            if win_art["pred_val"] is not None:
                sm_val_win = apply_causal_ema(pd.read_parquet(win_art["pred_val"]), alpha=best["ema_alpha"])
                sm_val_win.to_parquet(m_root / "pred_val.parquet", index=False)

            pair_k, ts_k, prob_k, _, seq_to_code, trk_to_code = _pack_non_excluded_rows(
                sm_dev_win, "prob", excluded_dev
            )
            y_true = _frame_labels_for_non_excluded(pair_k, ts_k, seq_to_code, trk_to_code, events_dev)
            cal = fit_platt_calibrator(prob_k, y_true)

            locked_models[m_name] = {
                "regime": best["regime"],
                "num_leaves": int(best["num_leaves"]),
                "ema_alpha": float(best["ema_alpha"]),
                "dev_pr_auc_env": float(best["dev_pr_auc_env"]),
                "dev_curve_pr_auc_env": float(best["dev_curve_pr_auc_env"]),
                "dev_lead_mean": float(best["dev_lead_mean"]),
                "thresholds": best["thresholds"],
                "platt_calibrator": cal,
                "best_iters": best["best_iters"],
                "grid_search": cand_records,
            }

    m6_v2_auc = locked_models["m6b_v2"]["dev_pr_auc_env"]
    m5_v2_auc = locked_models["m5_v2"]["dev_pr_auc_env"]
    promotion_passed = bool((m6_v2_auc > float(v1_m6_dev_pr_auc)) and (m6_v2_auc >= m5_v2_auc))

    lock = {
        "target_high_recall": float(target_high_recall),
        "dev_m3_recall": float(dev_m3_recall),
        "v1_m6_dev_pr_auc": float(v1_m6_dev_pr_auc),
        "promotion_passed": promotion_passed,
        "models": locked_models,
    }
    validate_dev_selection_lock_v2(lock)
    out_path = Path(out_lock_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return lock


def audit_stationary_fp(
    alarm_dfs: dict[str, pd.DataFrame],
    past_v2_val_df: pd.DataFrame,
    labels_val_csv: Path,
    exclude_val_csvs: list[Path],
    sehyun_dir: Path,
    *,
    speed_thresh_mps: float = STATIONARY_SPEED_MPS,
) -> pd.DataFrame:
    """Count frame and episode false alarms on stationary vehicles (`v_abs_10 < speed_thresh_mps`)."""
    validate_dataframe(past_v2_val_df, (*KEY_COLS, "v_abs_10"), "past_v2_val_df")
    _, excluded, _ = _load_sehyun_ground_truth(labels_val_csv, exclude_val_csvs, None, sehyun_dir)

    stat_rows = past_v2_val_df.loc[
        pd.to_numeric(past_v2_val_df["v_abs_10"], errors="coerce").fillna(99.0) < float(speed_thresh_mps),
        list(KEY_COLS),
    ].copy()
    stat_rows["seq_id"] = _normalize_series(stat_rows["seq_id"])
    stat_rows["track_id"] = _normalize_series(stat_rows["track_id"])
    stat_rows["timestep"] = pd.to_numeric(stat_rows["timestep"], errors="raise").astype(np.int64)
    if excluded:
        keep_ex = [
            (s, t) not in excluded
            for s, t in zip(stat_rows["seq_id"].tolist(), stat_rows["track_id"].tolist())
        ]
        stat_rows = stat_rows.loc[keep_ex].reset_index(drop=True)
    stat_rows = stat_rows.drop_duplicates(list(KEY_COLS)).reset_index(drop=True)
    n_stat_frames = len(stat_rows)
    n_stat_tracks = int(stat_rows[["seq_id", "track_id"]].drop_duplicates().shape[0])

    records: list[dict[str, Any]] = []
    for model_name, adf in alarm_dfs.items():
        validate_dataframe(adf, PRED_COLS, f"alarm_df[{model_name}]")
        norm_a = adf[list(PRED_COLS)].copy()
        norm_a["seq_id"] = _normalize_series(norm_a["seq_id"])
        norm_a["track_id"] = _normalize_series(norm_a["track_id"])
        norm_a["timestep"] = pd.to_numeric(norm_a["timestep"], errors="raise").astype(np.int64)
        norm_a["alarm"] = pd.to_numeric(norm_a["alarm"], errors="coerce").fillna(0).astype(np.int8)

        on_a = norm_a.loc[norm_a["alarm"] > 0, list(KEY_COLS)]
        joined = stat_rows.merge(on_a, on=list(KEY_COLS), how="inner")
        fp_frames = len(joined)
        if fp_frames == 0:
            fp_episodes = 0
            fp_tracks = 0
        else:
            fp_tracks = int(joined[["seq_id", "track_id"]].drop_duplicates().shape[0])
            s_c = pd.factorize(joined["seq_id"], sort=False)[0]
            t_c = pd.factorize(joined["track_id"], sort=False)[0]
            ts = joined["timestep"].to_numpy(dtype=np.int64)
            order = np.lexsort((ts, t_c, s_c))
            s_c, t_c, ts = s_c[order], t_c[order], ts[order]
            is_new = np.ones(fp_frames, dtype=bool)
            if fp_frames > 1:
                is_new[1:] = (s_c[1:] != s_c[:-1]) | (t_c[1:] != t_c[:-1]) | (ts[1:] != ts[:-1] + 1)
            fp_episodes = int(is_new.sum())

        records.append({
            "model": model_name,
            "stationary_speed_thresh_mps": float(speed_thresh_mps),
            "stationary_roi_frames": int(n_stat_frames),
            "stationary_roi_tracks": int(n_stat_tracks),
            "stationary_fp_frames": int(fp_frames),
            "stationary_fp_episodes": int(fp_episodes),
            "stationary_fp_tracks": int(fp_tracks),
            "stationary_fp_rate_per_10k_frames": (10_000.0 * fp_frames / n_stat_frames) if n_stat_frames > 0 else 0.0,
        })
    return pd.DataFrame(records)
