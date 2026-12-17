"""Unit and mock E2E tests for M6-v2 causal features, EMA smoothing, tuning/lock, and stationary audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsum.schema import (
    E2_FEATURE_COLS,
    HZ,
    PAST_FEATURE_COLS,
    PAST_V2_EXTRA_COLS,
    PAST_V2_FEATURE_COLS,
    make_mock_workspace,
    validate_dev_selection_lock_v2,
)


def _write_synthetic_shard(
    shard_dir: Path,
    rel_xy: np.ndarray,
    valid: np.ndarray,
    agent_meta: np.ndarray,
    ego_pose: np.ndarray,
    seq_ids: list[str],
    track_ids: list[list[str]],
) -> Path:
    shard_dir.mkdir(parents=True, exist_ok=True)
    np.save(shard_dir / "rel_xy.npy", rel_xy.astype(np.float32))
    np.save(shard_dir / "valid.npy", valid.astype(bool))
    np.save(shard_dir / "agent_meta.npy", agent_meta.astype(np.int8))
    np.save(shard_dir / "ego_pose.npy", ego_pose.astype(np.float64))
    pd.DataFrame({"row": np.arange(len(seq_ids), dtype=np.int64), "seq_id": seq_ids}).to_parquet(
        shard_dir / "seq_ids.parquet", index=False
    )
    trk_rows = [
        {"row": r, "slot": s, "track_id": tid}
        for r, tids in enumerate(track_ids)
        for s, tid in enumerate(tids)
    ]
    pd.DataFrame(trk_rows).to_parquet(shard_dir / "track_ids.parquet", index=False)
    (shard_dir / "meta.json").write_text(json.dumps({"type_names": ["vehicle", "pedestrian", "motorcyclist", "cyclist", "bus"]}), encoding="utf-8")
    return shard_dir


def test_past_v2_strict_causality_and_stationary_on_curve(tmp_path):
    from tsum.features.past_features_v2 import extract_past_v2_extra_shard

    n_steps = 60
    t = np.arange(n_steps, dtype=np.float64) / HZ
    # Ego turning left on a circle of radius R=40 m at v=12 m/s (omega=0.3 rad/s)
    r_turn = 40.0
    omega = 0.3
    theta = omega * t
    ego_pose = np.zeros((1, n_steps, 3), dtype=np.float64)
    ego_pose[0, :, 0] = r_turn * np.sin(theta)
    ego_pose[0, :, 1] = r_turn * (1.0 - np.cos(theta))
    ego_pose[0, :, 2] = theta

    # Slot 0: truly stationary parked car in world coordinates ahead-left of ego at tc=35
    tc = 35
    ex_tc, ey_tc, h_tc = ego_pose[0, tc]
    wx_park = ex_tc + np.cos(h_tc) * 18.0 - np.sin(h_tc) * 3.2
    wy_park = ey_tc + np.sin(h_tc) * 18.0 + np.cos(h_tc) * 3.2
    dx = wx_park - ego_pose[0, :, 0]
    dy = wy_park - ego_pose[0, :, 1]
    cos_h = np.cos(ego_pose[0, :, 2])
    sin_h = np.sin(ego_pose[0, :, 2])

    rel_xy = np.zeros((1, 2, n_steps, 2), dtype=np.float32)
    rel_xy[0, 0, :, 0] = cos_h * dx + sin_h * dy
    rel_xy[0, 0, :, 1] = -sin_h * dx + cos_h * dy
    # Slot 1: moving car parallel to ego at constant ego-frame (15, -3.5)
    rel_xy[0, 1, :, 0] = 15.0
    rel_xy[0, 1, :, 1] = -3.5

    valid = np.ones((1, 2, n_steps), dtype=bool)
    agent_meta = np.array([[[0, 2], [0, 2]]], dtype=np.int8)

    shard1 = _write_synthetic_shard(tmp_path / "s1", rel_xy, valid, agent_meta, ego_pose, ["seq0"], [["parked", "moving"]])
    idx = np.array([[0, tc, 0], [0, tc, 1]], dtype=np.int64)
    df1 = extract_past_v2_extra_shard(shard1, idx)

    assert list(df1.columns) == ["seq_id", "track_id", "timestep", *PAST_V2_EXTRA_COLS]
    assert np.isfinite(df1[list(PAST_V2_EXTRA_COLS)].to_numpy()).all()

    parked = df1[df1["track_id"] == "parked"].iloc[0]
    moving = df1[df1["track_id"] == "moving"].iloc[0]
    assert parked["v_abs_10"] < 0.05
    assert parked["net_disp_world_10"] < 0.05
    assert parked["v_ratio_ego"] < 0.05
    assert moving["v_abs_10"] > 8.0
    assert parked["kappa_ego_05"] > 0.015

    # Strict causality: corrupt all frames > tc
    rel_xy_corrupt = rel_xy.copy()
    ego_corrupt = ego_pose.copy()
    rel_xy_corrupt[:, :, tc + 1 :, :] = 9999.0
    ego_corrupt[:, tc + 1 :, :] = -9999.0
    shard2 = _write_synthetic_shard(tmp_path / "s2", rel_xy_corrupt, valid, agent_meta, ego_corrupt, ["seq0"], [["parked", "moving"]])
    df2 = extract_past_v2_extra_shard(shard2, idx)
    np.testing.assert_array_equal(
        df1[list(PAST_V2_EXTRA_COLS)].to_numpy(),
        df2[list(PAST_V2_EXTRA_COLS)].to_numpy(),
    )


def test_past_v2_neighbor_flow_separates_curve_platoon_vs_cutin(tmp_path):
    from tsum.features.past_features_v2 import extract_past_v2_extra_shard

    n_steps = 50
    t = np.arange(n_steps, dtype=np.float64) / HZ
    ego_pose = np.zeros((2, n_steps, 3), dtype=np.float64)
    ego_pose[:, :, 0] = 15.0 * t

    # Seq 0: 3 neighbors all drifting right at vy=-1.0 m/s (road bending right ahead).
    # Slot 0 follows flow (vy=-1.0); Slot 1 cuts in faster (vy=-2.5).
    rel_xy = np.zeros((2, 5, n_steps, 2), dtype=np.float32)
    for slot, x0, y0, vy in (
        (0, 18.0, 3.5, -1.0),   # curve follower
        (1, 16.0, 3.5, -2.5),   # active cut-in from left
        (2, 24.0, 3.5, -1.0),   # moving neighbor 1
        (3, 28.0, -3.5, -1.0),  # moving neighbor 2
        (4, 32.0, 3.5, -1.0),   # moving neighbor 3
    ):
        rel_xy[0, slot, :, 0] = x0
        rel_xy[0, slot, :, 1] = y0 + vy * (t - t[35])

    # Seq 1: solo vehicle (no moving neighbors) — verify finite fallback
    rel_xy[1, 0, :, 0] = 15.0
    rel_xy[1, 0, :, 1] = 3.0 - 1.0 * (t - t[35])

    valid = np.zeros((2, 5, n_steps), dtype=bool)
    valid[0, :, :] = True
    valid[1, 0, :] = True
    agent_meta = np.full((2, 5, 2), -1, dtype=np.int8)
    agent_meta[0, :, :] = [0, 2]
    agent_meta[1, 0, :] = [0, 2]

    shard = _write_synthetic_shard(
        tmp_path / "nbr",
        rel_xy,
        valid,
        agent_meta,
        ego_pose,
        ["platoon", "solo"],
        [["follow", "cutin", "n1", "n2", "n3"], ["solo0", "x1", "x2", "x3", "x4"]],
    )
    idx = np.array([[0, 35, 0], [0, 35, 1], [1, 35, 0]], dtype=np.int64)
    df = extract_past_v2_extra_shard(shard, idx)

    fol = df[df["track_id"] == "follow"].iloc[0]
    cut = df[df["track_id"] == "cutin"].iloc[0]
    solo = df[df["track_id"] == "solo0"].iloc[0]

    assert fol["nbr_count_moving"] == 4.0
    assert abs(fol["target_vs_nbr_vy_app_10"]) < 0.15
    assert cut["target_vs_nbr_vy_app_10"] > 1.2
    assert cut["target_vs_nbr_heading_inward"] > fol["target_vs_nbr_heading_inward"]
    assert solo["nbr_count_moving"] == 0.0
    assert np.isfinite(solo[list(PAST_V2_EXTRA_COLS)].to_numpy(dtype=np.float64)).all()


def test_causal_ema_resets_on_gaps_and_is_causal():
    from tsum.eval.temporal_smooth import apply_causal_ema

    df = pd.DataFrame({
        "seq_id": ["s0"] * 5,
        "track_id": ["t0"] * 5,
        "timestep": [10, 11, 12, 15, 16],
        "prob": [0.2, 0.8, 0.4, 0.9, 0.1],
    })
    same = apply_causal_ema(df, alpha=1.0)
    np.testing.assert_allclose(same["prob"].to_numpy(), df["prob"].to_numpy())

    sm = apply_causal_ema(df, alpha=0.5)
    # t=10: 0.2; t=11: 0.5*0.8 + 0.5*0.2 = 0.5; t=12: 0.5*0.4 + 0.5*0.5 = 0.45
    # gap 12->15 resets: t=15: 0.9; t=16: 0.5*0.1 + 0.5*0.9 = 0.5
    np.testing.assert_allclose(sm["prob"].to_numpy(), [0.2, 0.5, 0.45, 0.9, 0.5])

    # Corrupt future timesteps (>11) and verify t=10,11 unchanged
    df_fut = df.copy()
    df_fut.loc[df_fut["timestep"] > 11, "prob"] = 0.99
    sm_fut = apply_causal_ema(df_fut, alpha=0.5)
    np.testing.assert_allclose(sm_fut["prob"].to_numpy()[:2], sm["prob"].to_numpy()[:2])


def test_sampler_v2_regime_weights_and_ema_lead_gate(tmp_path):
    from tsum.models.m6_v2 import sample_train_fit_rows_v2, select_best_ema_alpha

    # Build synthetic fit_df with curve positive, straight positive, curve neg, stationary neg
    rows = []
    for i in range(40):
        rows.append({
            "seq_id": f"s{i // 4}",
            "track_id": f"trk{i}",
            "timestep": 40,
            "kappa_ego": 0.01 if (i % 2 == 0) else 0.0,
            "kappa_ego_20": 0.01 if (i % 2 == 0) else 0.0,
            "v_abs_10": 0.1 if (i % 4 == 3) else 10.0,
        })
    fit_df = pd.DataFrame(rows)
    labels_csv = tmp_path / "labels.csv"
    pd.DataFrame([
        {"seq_id": "s0", "track_id": "trk0", "event_type": "cut_in", "t_cross_idx": 50},  # curve pos
        {"seq_id": "s0", "track_id": "trk1", "event_type": "cut_in", "t_cross_idx": 50},  # straight pos
    ]).to_csv(labels_csv, index=False)
    hn_csv = tmp_path / "hn.csv"
    pd.DataFrame([
        {"seq_id": "s0", "track_id": "trk2", "t_cross_idx": 50, "reason": "crossing", "x_at_cross": 15.0},  # curve HN
    ]).to_csv(hn_csv, index=False)

    df_a, w_a = sample_train_fit_rows_v2(fit_df, labels_csv, hn_csv, regime="A", seed=0)
    assert np.allclose(w_a, 1.0)

    df_b, w_b = sample_train_fit_rows_v2(fit_df, labels_csv, hn_csv, regime="B", seed=0)
    w_by_trk = dict(zip(df_b["track_id"], w_b))
    assert w_by_trk["trk0"] == pytest.approx(2.0)  # curve pos
    assert w_by_trk["trk1"] == pytest.approx(1.0)  # straight pos
    assert w_by_trk["trk2"] == pytest.approx(2.0)  # curve HN
    assert w_by_trk["trk3"] == pytest.approx(1.5)  # stationary neg

    # Lead-time hard gate: alpha=0.4 has higher PR-AUC but lead_mean=1.20 < 1.35 -> must be rejected
    candidates = [
        {"ema_alpha": 1.0, "dev_pr_auc_env": 0.430, "dev_curve_pr_auc_env": 0.12, "dev_lead_mean": 1.50},
        {"ema_alpha": 0.6, "dev_pr_auc_env": 0.440, "dev_curve_pr_auc_env": 0.14, "dev_lead_mean": 1.40},
        {"ema_alpha": 0.4, "dev_pr_auc_env": 0.460, "dev_curve_pr_auc_env": 0.16, "dev_lead_mean": 1.20},
    ]
    picked = select_best_ema_alpha(candidates, min_lead_mean=1.35)
    assert picked["ema_alpha"] == pytest.approx(0.6)

    # All below floor -> fallback to alpha=1.0
    all_low = [{**c, "dev_lead_mean": 1.0} for c in candidates]
    assert select_best_ema_alpha(all_low, min_lead_mean=1.35)["ema_alpha"] == pytest.approx(1.0)


def test_run_m6_v2_lock_guard_and_mock_e2e(tmp_path):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_m6_v2", root / "scripts/run_m6_v2.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ws = make_mock_workspace(tmp_path, n_seqs=4)
    tsum_root = tmp_path / "tsum_data"
    repo_results = tmp_path / "results"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"pbl:\n"
        f"  repo_dir: {tmp_path / 'pbl_repo'}\n"
        f"  data_root: {ws['cache_root'].parent.parent}\n"
        f"  sehyun_dir: {ws['sehyun_dir']}\n"
        f"  cache_dir: {ws['cache_root']}\n"
        f"  av2_dir: {ws['av2_val'].parent}\n"
        f"  e2_ckpts: []\n"
        f"tsum_data_root: {tsum_root}\n"
        f"roi: {{x_min: 0.0, x_max: 35.0, y_abs: 8.0}}\n"
        f"split: {{fit_prefixes: ['0', '1', '2'], dev_prefixes: ['3'], val_split: val}}\n"
        f"eval: {{seeds: [0], n_folds: 2, neg_ratio: 2}}\n",
        encoding="utf-8",
    )

    # Guard: val_freeze_v2 must fail without dev_selection_lock_v2.json
    with pytest.raises(FileNotFoundError, match="dev_selection_lock_v2.json"):
        mod.main([
            "--stage", "val_freeze_v2",
            "--config", str(cfg_path),
            "--tsum-root", str(tsum_root),
            "--results-dir", str(repo_results),
        ])

    # Prepare minimal v1 artifacts that run_m6_v2 consumes (without touching v1 lock)
    from tsum.features.past_features import build_past_feature_table
    from tsum.models.m4_rule import _build_non_frag_alarm_index
    from tsum.labels.split import build_train_fit_dev_splits

    lbl_dir = tsum_root / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    # Build split CSVs for fit & dev
    train_lbl = pd.read_csv(ws["labels_train_dir"] / "labels_v0.3.1.csv", dtype=str)
    train_hn = pd.read_csv(ws["labels_train_dir"] / "hard_negatives.csv", dtype=str)
    split_dir = lbl_dir / "splits"
    split_info = build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], split_dir)
    fit_seqs = set(Path(split_info["fit_seqs"]).read_text(encoding="utf-8").splitlines())
    dev_seqs = set(Path(split_info["dev_seqs"]).read_text(encoding="utf-8").splitlines())
    train_lbl[train_lbl["seq_id"].isin(fit_seqs)].to_csv(split_dir / "labels_fit.csv", index=False)
    train_lbl[train_lbl["seq_id"].isin(dev_seqs)].to_csv(split_dir / "labels_dev.csv", index=False)
    train_hn[train_hn["seq_id"].isin(fit_seqs)].to_csv(split_dir / "hardneg_fit.csv", index=False)
    train_hn[train_hn["seq_id"].isin(dev_seqs)].to_csv(split_dir / "hardneg_dev.csv", index=False)

    # Build v1 merged features (past 26 + synthetic e2 16 + m6a_prob) + v1 lock + v1 val summary
    merged_dir = tsum_root / "features" / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    past_shards_dir = tsum_root / "features" / "past"
    rng = np.random.default_rng(7)
    part_frames = {}
    for sname in ("train-0", "train-1", "train-2", "train-3", "val"):
        sdir = ws["cache_root"] / sname
        r, t0, sl = _build_non_frag_alarm_index(
            np.load(sdir / "rel_xy.npy", mmap_mode="r"),
            np.load(sdir / "valid.npy", mmap_mode="r"),
            np.load(sdir / "agent_meta.npy", mmap_mode="r"),
        )
        idx = np.column_stack([r, t0 + 19, sl])
        pq = build_past_feature_table(sdir, idx, past_shards_dir / f"features_past_{sname}.parquet")
        df = pd.read_parquet(pq)
        for c in E2_FEATURE_COLS:
            df[c] = rng.normal(0.0, 0.2, len(df)).astype(np.float32)
        df["m6a_prob"] = np.clip(0.5 - 0.1 * df["abs_y_curv_tc"].to_numpy(), 0.01, 0.99).astype(np.float32)
        part_frames[sname] = df

    pd.concat([part_frames["train-0"], part_frames["train-1"], part_frames["train-2"]], ignore_index=True).to_parquet(
        merged_dir / "fit_features.parquet", index=False
    )
    part_frames["train-3"].to_parquet(merged_dir / "dev_features.parquet", index=False)
    part_frames["val"].to_parquet(merged_dir / "val_features.parquet", index=False)

    m6a_dir = tsum_root / "runs" / "m6a"
    m6a_dir.mkdir(parents=True, exist_ok=True)
    for split_k, fn in (("fit", "m6a_oof_fit.parquet"), ("dev", "m6a_pred_dev.parquet"), ("val", "m6a_pred_val.parquet")):
        df_m = pd.read_parquet(merged_dir / f"{split_k}_features.parquet")[["seq_id", "track_id", "timestep", "m6a_prob"]]
        df_m.to_parquet(m6a_dir / fn, index=False)

    eval_dir = tsum_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    v1_lock = {
        "selected_m6": "m6b",
        "target_high_recall": 0.80,
        "dev_m3_recall": 0.80,
        "pr_auc_env": {"m5": 0.1, "m6a": 0.1, "m6b": 0.1, "m6b_no_oof": 0.1},
        "thresholds": {
            "m5": {"op_high_recall": 0.5, "op_balanced": 0.8},
            "m6a": {"op_high_recall": 0.5, "op_balanced": 0.8},
            "m6b": {"op_high_recall": 0.5, "op_balanced": 0.8},
            "m6b_no_oof": {"op_high_recall": 0.5, "op_balanced": 0.8},
        },
        "platt_calibrators": {
            k: {"a": 1.0, "b": -1.0} for k in ("m5", "m6a", "m6b", "m6b_no_oof")
        },
    }
    v1_lock_path = eval_dir / "dev_selection_lock.json"
    v1_lock_bytes = (json.dumps(v1_lock, indent=2) + "\n").encode("utf-8")
    v1_lock_path.write_bytes(v1_lock_bytes)

    # Create dummy v1 val alarm CSVs for stationary audit & webapp export
    val_eval_dir = eval_dir / "val"
    val_eval_dir.mkdir(parents=True, exist_ok=True)
    base_val = part_frames["val"][["seq_id", "track_id", "timestep"]].copy()
    base_val.assign(alarm=0).to_csv(val_eval_dir / "alarm_m1.csv", index=False)
    base_val.assign(alarm=0).to_csv(val_eval_dir / "alarm_m3_s0.csv", index=False)
    base_val.assign(prob=0.1, alarm=0).to_parquet(tsum_root / "runs" / "m6b" / "pred_val.parquet" if False else val_eval_dir / "prob_m6_v1.parquet", index=False)
    (tsum_root / "runs" / "m6b").mkdir(parents=True, exist_ok=True)
    base_val.assign(prob=0.1).to_parquet(tsum_root / "runs" / "m6b" / "pred_val.parquet", index=False)

    rc = mod.main([
        "--stage", "all",
        "--config", str(cfg_path),
        "--tsum-root", str(tsum_root),
        "--results-dir", str(repo_results),
        "--seeds", "0",
        "--n-boot", "10",
    ])
    assert rc == 0
    # v1 lock untouched
    assert v1_lock_path.read_bytes() == v1_lock_bytes
    lock_v2 = json.loads((eval_dir / "dev_selection_lock_v2.json").read_text(encoding="utf-8"))
    validate_dev_selection_lock_v2(lock_v2)
    assert (tsum_root / "features" / "merged" / "val_features_v2.parquet").is_file()
    v2_cols = set(pd.read_parquet(tsum_root / "features" / "merged" / "val_features_v2.parquet").columns)
    assert set(PAST_V2_FEATURE_COLS).issubset(v2_cols)
    assert (repo_results / "tables" / "stationary_fp_audit.csv").is_file()
    assert (repo_results / "tables" / "model_comparison.csv").is_file()
