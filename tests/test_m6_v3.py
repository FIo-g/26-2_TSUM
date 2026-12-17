"""Unit and mock E2E tests for Phase-2 M6-A-v2 (251d MLP) and M6-v3 multi-family stacking."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from tsum.models.m6_mlp import train_m6a_oof_and_predict
from tsum.models.m6_v3 import blend_probs_logit, train_hgb_v3_3seed, tune_and_lock_v3_on_dev
from tsum.schema import (
    E2_FEATURE_COLS,
    KEY_COLS,
    LABEL_COLS,
    PAST_V2_FEATURE_COLS,
    make_mock_workspace,
    validate_dev_selection_lock_v3,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synth_v2_split(
    seq_ids: list[str],
    pos_seq_idx: int,
    seed: int,
    *,
    emb_dim: int = 16,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    all_feat = [*PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS]
    rows = []
    emb_rows = []
    for si, sid in enumerate(seq_ids):
        for trk_i, tid in enumerate(["veh_a", "veh_b"]):
            is_pos_trk = (si == pos_seq_idx) and (trk_i == 0)
            for tc in range(25, 65):
                y_flag = is_pos_trk and (30 <= tc <= 55)
                vals = rng.normal(0.0, 0.4, size=len(all_feat)).astype(np.float32)
                if y_flag:
                    vals[0] += 1.5
                    vals[1] -= 1.2
                rec: dict[str, object] = {"seq_id": sid, "track_id": tid, "timestep": tc}
                for col, v in zip(all_feat, vals):
                    rec[col] = float(v)
                rec["kappa_ego"] = 0.004 if si % 2 == 1 else 0.0
                rec["kappa_ego_20"] = rec["kappa_ego"]
                rec["v_abs_10"] = 0.1 if (not y_flag and trk_i == 1) else 8.0
                rows.append(rec)
                e = rng.normal(0.6 if y_flag else -0.2, 0.3, size=emb_dim).astype(np.float32)
                emb_rows.append(e)
    df = pd.DataFrame(rows)
    emb = np.vstack(emb_rows)
    lbl = pd.DataFrame(
        [(seq_ids[pos_seq_idx], "veh_a", "cut_in", 30, 55, 55, "left", "v0.3.1")],
        columns=LABEL_COLS,
    )
    return df, emb, lbl


def test_blend_probs_logit_is_strictly_monotone_and_bounded() -> None:
    p1 = np.linspace(0.01, 0.99, 25)
    p2 = np.full(25, 0.3)
    p3 = np.full(25, 0.6)
    blended = blend_probs_logit(p1, p2, p3, (0.6, 0.25, 0.15))
    assert np.all(np.diff(blended) > 0)
    assert float(blended.min()) > 0.0 and float(blended.max()) < 1.0


def test_m6a_v2_251d_regime_b_and_v3_stacker_lock(tmp_path: Path) -> None:
    ws = make_mock_workspace(tmp_path / "ws", n_seqs=6)
    fit_seqs = [f"0000_{i:04d}" for i in range(6)]
    dev_seqs = [f"3000_{i:04d}" for i in range(4)]
    val_seqs = [f"val_{i:04d}" for i in range(4)]

    fit_df, fit_emb, lbl_fit = _make_synth_v2_split(fit_seqs, 0, seed=10, emb_dim=16)
    # Add second positive scenario so 3-fold StratifiedGroupKFold has >= 2 pos groups
    fit_df.loc[(fit_df["seq_id"] == fit_seqs[1]) & (fit_df["track_id"] == "veh_a") & (fit_df["timestep"].between(30, 55)), "x_tc"] += 1.5
    fit_df.loc[(fit_df["seq_id"] == fit_seqs[2]) & (fit_df["track_id"] == "veh_a") & (fit_df["timestep"].between(30, 55)), "x_tc"] += 1.5
    lbl_fit = pd.DataFrame(
        [
            (fit_seqs[0], "veh_a", "cut_in", 30, 55, 55, "left", "v0.3.1"),
            (fit_seqs[1], "veh_a", "cut_in", 30, 55, 55, "left", "v0.3.1"),
            (fit_seqs[2], "veh_a", "cut_in", 30, 55, 55, "left", "v0.3.1"),
        ],
        columns=LABEL_COLS,
    )
    dev_df, dev_emb, lbl_dev = _make_synth_v2_split(dev_seqs, 0, seed=20, emb_dim=16)
    val_df, val_emb, _ = _make_synth_v2_split(val_seqs, 0, seed=30, emb_dim=16)

    lbl_fit_p = tmp_path / "labels_fit.csv"
    lbl_dev_p = tmp_path / "labels_dev.csv"
    lbl_fit.to_csv(lbl_fit_p, index=False)
    lbl_dev.to_csv(lbl_dev_p, index=False)

    m6a_out = train_m6a_oof_and_predict(
        fit_df, fit_emb, lbl_fit_p, dev_df, dev_emb, val_df, val_emb,
        tmp_path / "runs/m6a_v2",
        neg_ratio=10, seeds=(0,), n_folds=3, epochs=3, batch_size=64, device="cpu",
        tabular_cols=(*PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS),
        regime="B", prob_col_name="m6a_v2_prob", file_prefix="m6a_v2",
    )
    metrics = json.loads(m6a_out["metrics_json"].read_text(encoding="utf-8"))
    assert metrics["tabular_dim"] == len(PAST_V2_FEATURE_COLS) + len(E2_FEATURE_COLS)
    assert metrics["in_dim"] == metrics["tabular_dim"] + 16
    assert metrics["regime"] == "B"

    fit_df["m6a_v2_prob"] = pd.read_parquet(m6a_out["oof_fit"])["m6a_v2_prob"].to_numpy(dtype=np.float32)
    dev_df["m6a_v2_prob"] = pd.read_parquet(m6a_out["pred_dev"])["m6a_v2_prob"].to_numpy(dtype=np.float32)
    val_df["m6a_v2_prob"] = pd.read_parquet(m6a_out["pred_val"])["m6a_v2_prob"].to_numpy(dtype=np.float32)

    # Verify HGB 3-seed trainer directly
    fcols = [*PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS, "m6a_v2_prob"]
    hgb_art = train_hgb_v3_3seed(
        fit_df, lbl_fit_p, None, dev_df, val_df, fcols, tmp_path / "hgb_unit",
        regime="B", max_leaf_nodes=15, seeds=(0,), max_iter=50, step_iter=25,
    )
    p_hgb = pd.read_parquet(hgb_art["pred_dev"])["prob"].to_numpy()
    assert np.isfinite(p_hgb).all() and (p_hgb >= 0.0).all() and (p_hgb <= 1.0).all()

    lock_path = tmp_path / "eval/dev_selection_lock_v3.json"
    lock = tune_and_lock_v3_on_dev(
        fit_df=fit_df, dev_df=dev_df, val_df=val_df,
        labels_fit_csv=lbl_fit_p, hardneg_fit_csv=None,
        labels_dev_csv=lbl_dev_p, exclude_dev_csvs=[], hardneg_dev_csv=None,
        dev_shard_path=ws["cache_root"] / "train-3",
        sehyun_dir=ws["sehyun_dir"],
        dev_m3_recall=0.80, v2_m6_dev_pr_auc=0.10,
        runs_root=tmp_path / "runs", out_lock_json=lock_path,
        seeds=(0,), regimes=("B",), num_leaves_grid=(15,),
        stack_weights_grid=((0.7, 0.2, 0.1), (1.0, 0.0, 0.0)),
        ema_alphas=(1.0,), hgb_max_iter=50,
    )
    validate_dev_selection_lock_v3(lock)
    assert lock_path.is_file()
    assert (tmp_path / "runs/m6_v3/pred_val.parquet").is_file()
    assert (tmp_path / "runs/lgbm_v3/pred_val.parquet").is_file()
    assert (tmp_path / "runs/hgb_v3/pred_val.parquet").is_file()


def test_validate_dev_selection_lock_v3_rejects_bad_weights() -> None:
    bad = {
        "target_high_recall": 0.81,
        "dev_m3_recall": 0.81,
        "v2_m6_dev_pr_auc": 0.52,
        "promotion_passed": True,
        "models": {
            k: {
                "dev_pr_auc_env": 0.5,
                "dev_curve_pr_auc_env": 0.2,
                "dev_lead_mean": 1.4,
                "thresholds": {"op_high_recall": 0.6, "op_balanced": 0.8},
                "platt_calibrator": {"a": 1.0, "b": -2.0},
            }
            for k in ("m6a_v2", "lgbm_v3", "hgb_v3", "m6_v3")
        },
    }
    with pytest.raises(ValueError, match="stack_weights"):
        validate_dev_selection_lock_v3(bad)
