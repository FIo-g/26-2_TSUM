"""Phase-2 M6-v3 multi-family stacking (M6-A-v2 251d MLP + LightGBM-v3 + HistGradientBoosting-v3)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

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
from tsum.models.m5_lgbm import _assert_disjoint_fit_dev, _normalize_series
from tsum.models.m6_v2 import (
    DEFAULT_MIN_LEAD_MEAN_S,
    DEFAULT_NUM_LEAVES,
    DEFAULT_REGIMES,
    _curve_seq_set,
    sample_train_fit_rows_v2,
    select_best_ema_alpha,
    train_lgbm_v2_3seed,
)
from tsum.schema import (
    E2_FEATURE_COLS,
    KEY_COLS,
    PAST_V2_FEATURE_COLS,
    validate_dataframe,
    validate_dev_selection_lock_v3,
)

DEFAULT_STACK_WEIGHTS: tuple[tuple[float, float, float], ...] = (
    (1.00, 0.00, 0.00),
    (0.85, 0.15, 0.00),
    (0.75, 0.25, 0.00),
    (0.65, 0.35, 0.00),
    (0.50, 0.50, 0.00),
    (0.00, 1.00, 0.00),
    (0.85, 0.00, 0.15),
    (0.75, 0.15, 0.10),
    (0.65, 0.25, 0.10),
    (0.55, 0.35, 0.10),
    (0.60, 0.20, 0.20),
    (0.50, 0.30, 0.20),
)


def blend_probs_logit(
    p_lgbm: np.ndarray,
    p_hgb: np.ndarray,
    p_mlp: np.ndarray,
    weights: tuple[float, float, float],
) -> np.ndarray:
    """Strictly monotone log-odds blend of `(LGBM, HGB, MLP)` probabilities."""
    w_l, w_h, w_m = (float(weights[0]), float(weights[1]), float(weights[2]))
    eps = 1e-6

    def _logit(p: np.ndarray) -> np.ndarray:
        c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
        return np.log(c / (1.0 - c))

    z = w_l * _logit(p_lgbm) + w_h * _logit(p_hgb) + w_m * _logit(p_mlp)
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def train_hgb_v3_3seed(
    fit_df: pd.DataFrame,
    labels_fit_csv: Path,
    hardneg_fit_csv: Path | None,
    dev_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    feature_cols: list[str],
    out_dir: Path,
    *,
    regime: str = "B",
    max_leaf_nodes: int = 63,
    seeds: tuple[int, ...] = (0, 1, 2),
    max_iter: int = 350,
    step_iter: int = 25,
) -> dict[str, Any]:
    """Train 3-seed sklearn HistGradientBoostingClassifier with scenario-disjoint early stopping."""
    req = [*KEY_COLS, *feature_cols]
    validate_dataframe(fit_df, req, "fit_df")
    validate_dataframe(dev_df, req, "dev_df")
    if val_df is not None:
        validate_dataframe(val_df, req, "val_df")
    _assert_disjoint_fit_dev(fit_df, dev_df)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X_dev = dev_df[feature_cols].to_numpy(dtype=np.float32)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32) if val_df is not None else None

    dev_preds = np.zeros(len(dev_df), dtype=np.float64)
    val_preds = np.zeros(len(val_df), dtype=np.float64) if val_df is not None else None
    best_iters: list[int] = []

    for seed in seeds:
        train_rows, sw = sample_train_fit_rows_v2(
            fit_df, labels_fit_csv, hardneg_fit_csv, regime=regime, seed=int(seed)
        )
        y_all = train_rows["y"].to_numpy(dtype=np.int32)
        if np.unique(y_all).size < 2:
            raise ValueError("Training split must contain both positive and negative rows")
        X_all = train_rows[feature_cols].to_numpy(dtype=np.float32)

        # Scenario-disjoint 80/20 early-stopping split
        uniq_seqs = pd.unique(_normalize_series(train_rows["seq_id"]))
        rng = np.random.default_rng(20_000 + int(seed))
        perm = rng.permutation(len(uniq_seqs))
        n_es = max(1, int(round(0.2 * len(uniq_seqs)))) if len(uniq_seqs) >= 5 else 0
        use_es = False
        is_es = np.zeros(len(y_all), dtype=bool)
        if n_es > 0:
            es_seqs = set(uniq_seqs[perm[:n_es]].tolist())
            is_es = _normalize_series(train_rows["seq_id"]).isin(es_seqs).to_numpy()
            if np.unique(y_all[~is_es]).size == 2 and np.unique(y_all[is_es]).size == 2:
                use_es = True

        min_leaf = min(50, max(2, len(X_all) // 20))
        clf = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_leaf_nodes=int(max_leaf_nodes),
            min_samples_leaf=min_leaf,
            l2_regularization=5.0,
            max_bins=255,
            early_stopping=False,
            warm_start=True,
            max_iter=int(step_iter),
            random_state=int(seed),
        )
        if use_es:
            X_tr, y_tr, sw_tr = X_all[~is_es], y_all[~is_es], sw[~is_es]
            X_va, y_va = X_all[is_es], y_all[is_es]
            best_ap = -1.0
            best_it = int(step_iter)
            best_clf: HistGradientBoostingClassifier | None = None
            stale = 0
            for it in range(int(step_iter), int(max_iter) + 1, int(step_iter)):
                clf.max_iter = it
                clf.fit(X_tr, y_tr, sample_weight=sw_tr)
                p_va = clf.predict_proba(X_va)[:, 1]
                ap = float(average_precision_score(y_va, p_va))
                if ap > best_ap + 1e-5:
                    best_ap = ap
                    best_it = it
                    best_clf = copy.deepcopy(clf)
                    stale = 0
                else:
                    stale += 1
                    if stale >= 3:
                        break
            assert best_clf is not None
            clf = best_clf
            best_iters.append(best_it)
        else:
            clf.max_iter = min(150, int(max_iter))
            clf.fit(X_all, y_all, sample_weight=sw)
            best_iters.append(int(clf.max_iter))

        dev_preds += np.clip(clf.predict_proba(X_dev)[:, 1].astype(np.float64), 0.0, 1.0)
        if val_preds is not None and X_val is not None:
            val_preds += np.clip(clf.predict_proba(X_val)[:, 1].astype(np.float64), 0.0, 1.0)

    n_s = max(len(seeds), 1)
    dev_preds /= n_s
    pred_dev_path = out_dir / "pred_dev_raw.parquet"
    dev_df[list(KEY_COLS)].assign(prob=dev_preds).to_parquet(pred_dev_path, index=False)

    pred_val_path: Path | None = None
    if val_df is not None and val_preds is not None:
        val_preds /= n_s
        pred_val_path = out_dir / "pred_val_raw.parquet"
        val_df[list(KEY_COLS)].assign(prob=val_preds).to_parquet(pred_val_path, index=False)

    return {
        "pred_dev": pred_dev_path,
        "pred_val": pred_val_path,
        "best_iters": best_iters,
    }


def _eval_dev_prob_candidate(
    dev_prob_df: pd.DataFrame,
    labels_dev_csv: Path,
    exclude_dev_csvs: list[Path],
    curve_excl_list: list[Path],
    hardneg_dev_csv: Path | None,
    sehyun_dir: Path,
    target_high_recall: float,
) -> dict[str, Any]:
    curve_df, auc_env, _ = compute_episode_pr_curve(
        labels_dev_csv, dev_prob_df, exclude_dev_csvs, hardneg_dev_csv, sehyun_dir
    )
    hr_row, bal_row = _pick_operating_points(curve_df, target_high_recall)
    _, c_auc_env, _ = compute_episode_pr_curve(
        labels_dev_csv, dev_prob_df, curve_excl_list, hardneg_dev_csv, sehyun_dir
    )
    lead_mean = hr_row.get("lead_mean")
    return {
        "dev_pr_auc_env": float(auc_env),
        "dev_curve_pr_auc_env": float(c_auc_env) if np.isfinite(c_auc_env) else 0.0,
        "dev_lead_mean": float(lead_mean) if (lead_mean is not None and np.isfinite(lead_mean)) else 0.0,
        "thresholds": {
            "op_high_recall": float(hr_row["threshold"]),
            "op_balanced": float(bal_row["threshold"]),
        },
    }


def tune_and_lock_v3_on_dev(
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
    v2_m6_dev_pr_auc: float,
    runs_root: Path,
    out_lock_json: Path,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    regimes: tuple[str, ...] = DEFAULT_REGIMES,
    num_leaves_grid: tuple[int, ...] = DEFAULT_NUM_LEAVES,
    stack_weights_grid: tuple[tuple[float, float, float], ...] = DEFAULT_STACK_WEIGHTS,
    ema_alphas: tuple[float, ...] = (1.0, 0.6),
    min_lead_mean: float = DEFAULT_MIN_LEAD_MEAN_S,
    hgb_max_iter: int = 350,
) -> dict[str, Any]:
    """Tune `lgbm_v3`, `hgb_v3`, standalone `m6a_v2`, and log-odds meta-stack `m6_v3` strictly on `train-dev`."""
    validate_dataframe(fit_df, (*KEY_COLS, *PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS, "m6a_v2_prob"), "fit_df")
    validate_dataframe(dev_df, (*KEY_COLS, *PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS, "m6a_v2_prob"), "dev_df")
    if val_df is not None:
        validate_dataframe(val_df, (*KEY_COLS, *PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS, "m6a_v2_prob"), "val_df")

    target_high_recall = max(0.80, float(dev_m3_recall))
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    fcols = [*PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS, "m6a_v2_prob"]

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

    def _fit_platt(df_p: pd.DataFrame) -> dict[str, float]:
        pair_k, ts_k, prob_k, _, s_code, t_code = _pack_non_excluded_rows(df_p, "prob", excluded_dev)
        y_t = _frame_labels_for_non_excluded(pair_k, ts_k, s_code, t_code, events_dev)
        return fit_platt_calibrator(prob_k, y_t)

    locked_models: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp_str:
        straight_excl = Path(tmp_str) / "dev_straight_excl.csv"
        dev_pairs.loc[~dev_pairs["seq_id"].isin(curve_seqs), ["seq_id", "track_id"]].assign(
            reason="직선장면"
        ).to_csv(straight_excl, index=False)
        curve_excl_list = [*exclude_dev_csvs, straight_excl]

        # 1. Standalone M6-A-v2 (251d MLP) evaluation on dev
        mlp_dev_df = dev_df[list(KEY_COLS)].assign(prob=dev_df["m6a_v2_prob"].to_numpy(dtype=np.float64))
        mlp_val_df = val_df[list(KEY_COLS)].assign(prob=val_df["m6a_v2_prob"].to_numpy(dtype=np.float64)) if val_df is not None else None
        mlp_eval = _eval_dev_prob_candidate(
            mlp_dev_df, labels_dev_csv, exclude_dev_csvs, curve_excl_list, hardneg_dev_csv, sehyun_dir, target_high_recall
        )
        locked_models["m6a_v2"] = {
            **mlp_eval,
            "ema_alpha": 1.0,
            "platt_calibrator": _fit_platt(mlp_dev_df),
        }

        # 2. LightGBM-v3 grid on dev
        lgbm_root = runs_root / "lgbm_v3"
        lgbm_cands: list[dict[str, Any]] = []
        lgbm_arts: dict[tuple[str, int], dict[str, Any]] = {}
        for regime in regimes:
            for nl in num_leaves_grid:
                art = train_lgbm_v2_3seed(
                    fit_df, labels_fit_csv, hardneg_fit_csv, dev_df, val_df, fcols,
                    lgbm_root / f"reg{regime}_L{nl}", regime=regime, num_leaves=nl, seeds=seeds,
                )
                lgbm_arts[(regime, nl)] = art
                ev = _eval_dev_prob_candidate(
                    pd.read_parquet(art["pred_dev"]), labels_dev_csv, exclude_dev_csvs,
                    curve_excl_list, hardneg_dev_csv, sehyun_dir, target_high_recall,
                )
                lgbm_cands.append({"regime": regime, "num_leaves": int(nl), "ema_alpha": 1.0, "best_iters": art["best_iters"], **ev})

        best_lgbm = select_best_ema_alpha(lgbm_cands, min_lead_mean=min_lead_mean)
        win_lgbm = lgbm_arts[(best_lgbm["regime"], best_lgbm["num_leaves"])]
        lgbm_dev_df = pd.read_parquet(win_lgbm["pred_dev"])
        lgbm_dev_df.to_parquet(lgbm_root / "pred_dev.parquet", index=False)
        lgbm_val_df = pd.read_parquet(win_lgbm["pred_val"]) if win_lgbm["pred_val"] is not None else None
        if lgbm_val_df is not None:
            lgbm_val_df.to_parquet(lgbm_root / "pred_val.parquet", index=False)
        locked_models["lgbm_v3"] = {
            **best_lgbm,
            "platt_calibrator": _fit_platt(lgbm_dev_df),
            "grid_search": lgbm_cands,
        }

        # 3. HistGradientBoosting-v3 grid on dev
        hgb_root = runs_root / "hgb_v3"
        hgb_cands: list[dict[str, Any]] = []
        hgb_arts: dict[tuple[str, int], dict[str, Any]] = {}
        for regime in regimes:
            for nl in num_leaves_grid:
                art = train_hgb_v3_3seed(
                    fit_df, labels_fit_csv, hardneg_fit_csv, dev_df, val_df, fcols,
                    hgb_root / f"reg{regime}_L{nl}", regime=regime, max_leaf_nodes=nl,
                    seeds=seeds, max_iter=hgb_max_iter,
                )
                hgb_arts[(regime, nl)] = art
                ev = _eval_dev_prob_candidate(
                    pd.read_parquet(art["pred_dev"]), labels_dev_csv, exclude_dev_csvs,
                    curve_excl_list, hardneg_dev_csv, sehyun_dir, target_high_recall,
                )
                hgb_cands.append({"regime": regime, "num_leaves": int(nl), "ema_alpha": 1.0, "best_iters": art["best_iters"], **ev})

        best_hgb = select_best_ema_alpha(hgb_cands, min_lead_mean=min_lead_mean)
        win_hgb = hgb_arts[(best_hgb["regime"], best_hgb["num_leaves"])]
        hgb_dev_df = pd.read_parquet(win_hgb["pred_dev"])
        hgb_dev_df.to_parquet(hgb_root / "pred_dev.parquet", index=False)
        hgb_val_df = pd.read_parquet(win_hgb["pred_val"]) if win_hgb["pred_val"] is not None else None
        if hgb_val_df is not None:
            hgb_val_df.to_parquet(hgb_root / "pred_val.parquet", index=False)
        locked_models["hgb_v3"] = {
            **best_hgb,
            "platt_calibrator": _fit_platt(hgb_dev_df),
            "grid_search": hgb_cands,
        }

        # 4. Multi-family log-odds meta-stack (`m6_v3`) on dev
        stack_root = runs_root / "m6_v3"
        stack_root.mkdir(parents=True, exist_ok=True)
        p_l_dev = lgbm_dev_df["prob"].to_numpy(dtype=np.float64)
        p_h_dev = hgb_dev_df["prob"].to_numpy(dtype=np.float64)
        p_m_dev = mlp_dev_df["prob"].to_numpy(dtype=np.float64)

        stack_cands: list[dict[str, Any]] = []
        for w_tuple in stack_weights_grid:
            raw_blend = dev_df[list(KEY_COLS)].assign(prob=blend_probs_logit(p_l_dev, p_h_dev, p_m_dev, w_tuple))
            for alpha in ema_alphas:
                sm_blend = apply_causal_ema(raw_blend, alpha=alpha)
                ev = _eval_dev_prob_candidate(
                    sm_blend, labels_dev_csv, exclude_dev_csvs, curve_excl_list,
                    hardneg_dev_csv, sehyun_dir, target_high_recall,
                )
                stack_cands.append({
                    "stack_weights": {"lgbm": float(w_tuple[0]), "hgb": float(w_tuple[1]), "mlp": float(w_tuple[2])},
                    "ema_alpha": float(alpha),
                    **ev,
                })

        best_stack = select_best_ema_alpha(stack_cands, min_lead_mean=min_lead_mean)
        bw = best_stack["stack_weights"]
        w_opt = (float(bw["lgbm"]), float(bw["hgb"]), float(bw["mlp"]))
        sm_dev_stack = apply_causal_ema(
            dev_df[list(KEY_COLS)].assign(prob=blend_probs_logit(p_l_dev, p_h_dev, p_m_dev, w_opt)),
            alpha=best_stack["ema_alpha"],
        )
        sm_dev_stack.to_parquet(stack_root / "pred_dev.parquet", index=False)

        if val_df is not None and lgbm_val_df is not None and hgb_val_df is not None and mlp_val_df is not None:
            sm_val_stack = apply_causal_ema(
                val_df[list(KEY_COLS)].assign(
                    prob=blend_probs_logit(
                        lgbm_val_df["prob"].to_numpy(dtype=np.float64),
                        hgb_val_df["prob"].to_numpy(dtype=np.float64),
                        mlp_val_df["prob"].to_numpy(dtype=np.float64),
                        w_opt,
                    )
                ),
                alpha=best_stack["ema_alpha"],
            )
            sm_val_stack.to_parquet(stack_root / "pred_val.parquet", index=False)

        locked_models["m6_v3"] = {
            **best_stack,
            "platt_calibrator": _fit_platt(sm_dev_stack),
            "grid_search": stack_cands,
        }

    promotion_passed = bool(locked_models["m6_v3"]["dev_pr_auc_env"] > float(v2_m6_dev_pr_auc))
    lock = {
        "target_high_recall": float(target_high_recall),
        "dev_m3_recall": float(dev_m3_recall),
        "v2_m6_dev_pr_auc": float(v2_m6_dev_pr_auc),
        "promotion_passed": promotion_passed,
        "models": locked_models,
    }
    validate_dev_selection_lock_v3(lock)
    out_path = Path(out_lock_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return lock
