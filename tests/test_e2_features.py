import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from tsum.features.e2_features import extract_e2_features_and_embeddings, summarize_e2_predictions
from tsum.models.m6_mlp import CutInMLP, make_scenario_folds, train_m6a_oof_and_predict
from tsum.schema import (
    E2_FEATURE_COLS,
    HARDNEG_COLS,
    KEY_COLS,
    LABEL_COLS,
    OBS_STEPS,
    PAST_FEATURE_COLS,
    PRED_COLS,
    make_mock_workspace,
)


def test_summarize_e2_predictions_unsigned_y_and_no_crossing_fallback(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    past_xy = np.column_stack([np.full(20, 15.0), np.linspace(-3.4, -2.2, 20)])
    pred_s0 = np.column_stack([np.full(30, 15.0), np.linspace(-2.1, -0.2, 30)])
    pred_seeds = np.stack([pred_s0, pred_s0 + 0.1, pred_s0 - 0.1], axis=0)
    cv_xy = np.column_stack([np.full(30, 15.0), np.full(30, -2.2)])
    ego_pose = np.column_stack([np.arange(110) * 1.5, np.zeros(110), np.zeros(110)])
    summary = summarize_e2_predictions(past_xy, pred_seeds, cv_xy, ego_pose, tc=30, sehyun_dir=ws["sehyun_dir"])
    assert tuple(summary) == E2_FEATURE_COLS
    assert summary["y_curv_pred_25s"] >= 0.0  # unsigned |y_curv_pred|
    assert summary["e2_rule_alarm_vote"] == 1.0 and summary["seed_std_3s"] > 0.0

    far_pred = np.column_stack([np.full(30, 15.0), np.full(30, -3.5)])
    no_cross = summarize_e2_predictions(
        past_xy, np.stack([far_pred] * 3), far_pred, ego_pose, tc=30, sehyun_dir=ws["sehyun_dir"]
    )
    assert (
        no_cross["t_cross_pred"] == 31.0
        and no_cross["x_at_cross_pred"] == 15.0
        and no_cross["stay_ratio_after_cross"] == 0.0
    )


def test_extract_e2_features_embeddings_cat0_neighbor_and_dev_m3(tmp_path):
    pbl_repo = Path("/Users/taehyeong/Documents/GitHub/26-2_PBL")
    if not (pbl_repo / "bevtraj" / "model.py").is_file():
        return
    if str(pbl_repo) not in sys.path:
        sys.path.insert(0, str(pbl_repo))
    from bevtraj.model import TrajModel

    ws = make_mock_workspace(tmp_path, n_seqs=2)
    # Add an object_category == 0 neighbor close to slot 0 at tc=30 to ensure it is retained as neighbor
    rel_xy = np.load(ws["cache_val"] / "rel_xy.npy")
    valid = np.load(ws["cache_val"] / "valid.npy")
    agent_meta = np.load(ws["cache_val"] / "agent_meta.npy")
    rel_xy[0, 3, :, 0] = 17.0
    rel_xy[0, 3, :, 1] = 2.0
    valid[0, 3, :] = True
    agent_meta[0, 3] = (0, 0)  # vehicle, object_category == 0
    np.save(ws["cache_val"] / "rel_xy.npy", rel_xy)
    np.save(ws["cache_val"] / "valid.npy", valid)
    np.save(ws["cache_val"] / "agent_meta.npy", agent_meta)

    hp_cfg = {
        "window": {"obs_steps": OBS_STEPS, "pred_steps": 30, "neighbors_k": 16, "neighbor_radius_m": 30.0},
        "frozen": {"cv_fit_steps": 10},
        "preprocess": {"bev": {"x_min": 0.0, "x_max": 50.0, "y_abs": 15.0}},
        "model": {
            "d_model": 32,
            "nhead": 4,
            "ff": 64,
            "temporal_layers": 1,
            "social_layers": 1,
            "dropout": 0.0,
            "input_scale": [50.0, 15.0, 15.0, 15.0],
        },
    }
    ckpts = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        m = TrajModel(hp_cfg)
        sd = {f"model.{k}": v for k, v in m.state_dict().items()}
        assert "model.input_scale" not in sd  # non-persistent buffer must be restored from cfg
        ckpt_p = tmp_path / f"real_ckpt_s{seed}.ckpt"
        torch.save({"hyper_parameters": {"cfg": hp_cfg}, "state_dict": sd}, ckpt_p)
        ckpts.append(str(ckpt_p))

    cfg = {
        "pbl": {
            "repo_dir": str(pbl_repo),
            "data_root": str(tmp_path),
            "cache_dir": str(ws["cache_root"]),
            "sehyun_dir": str(ws["sehyun_dir"]),
            "e2_ckpts": ckpts,
        }
    }
    roi_idx = np.array([[0, 30, 0], [0, 31, 0], [0, 30, 1]], dtype=np.int64)
    dev_m3_dir = tmp_path / "dev_m3"
    pq_path, emb_path = extract_e2_features_and_embeddings(
        cfg, "val", roi_idx, tmp_path / "e2_out", device="cpu", dev_m3_out_dir=dev_m3_dir
    )
    df = pd.read_parquet(pq_path)
    emb = np.load(emb_path)
    assert tuple(df.columns) == (*KEY_COLS, *E2_FEATURE_COLS)
    assert len(df) == 3
    assert emb.shape == (3, 32) and emb.dtype == np.float16
    assert np.isfinite(emb.astype(np.float32)).all()
    assert np.isfinite(df[list(E2_FEATURE_COLS)].to_numpy()).all()
    for s in (0, 1, 2):
        m3_df = pd.read_csv(dev_m3_dir / f"alarm_m3_dev_s{s}.csv")
        assert tuple(m3_df.columns) == PRED_COLS and len(m3_df) == 3

    # Exact parity check against bevtraj.dataset.make_window + TrajModel.predict (with cat==0 neighbor!)
    from bevtraj.cache import open_shard
    from bevtraj.dataset import make_window

    shard = open_shard(ws["cache_val"])
    sample = make_window(shard, shard, 0, 30 - OBS_STEPS + 1, 0, hp_cfg, smooth=False)
    assert sample["agent_pad"][:2].tolist() == [False, False]  # target + cat==0 neighbor (slot 3) retained
    # Verify extracting with single ckpt matches make_window prediction on seed 0
    m0 = TrajModel(hp_cfg)
    ckpt0 = torch.load(ckpts[0], map_location="cpu", weights_only=True)
    m0.load_state_dict({k[6:]: v for k, v in ckpt0["state_dict"].items()})
    m0.eval()
    with torch.inference_mode():
        batch_s = {k: torch.from_numpy(v).unsqueeze(0) for k, v in sample.items() if k in ("obs_xy", "obs_valid", "time_pad", "agent_pad", "cv")}
        pred_ref = m0.predict(batch_s)[0].numpy()
    cfg_s0 = {"pbl": {**cfg["pbl"], "e2_ckpts": [ckpts[0]]}}
    pq_s0, _ = extract_e2_features_and_embeddings(cfg_s0, "val", roi_idx[:1], tmp_path / "e2_s0", device="cpu")
    df_s0 = pd.read_parquet(pq_s0)
    # y_curv_pred_3s on straight ego_pose (row 0) must equal |pred_ref[-1, 1]|
    assert np.isclose(float(df_s0["y_curv_pred_3s"].iloc[0]), abs(float(pred_ref[-1, 1])), atol=1e-5)


def test_m6a_oof_disjoint_scenarios_excludes_ambiguous_and_logs_best_epoch(tmp_path):
    rng = np.random.default_rng(0)
    cols = list(KEY_COLS) + list(PAST_FEATURE_COLS) + list(E2_FEATURE_COLS)

    def make_df(n_seqs, offset, *, separable=False):
        rows = []
        for s in range(n_seqs):
            is_pos_seq = separable and s < 3
            for t in range(20, 26):
                feats = {c: float(rng.normal(loc=2.5 if is_pos_seq else -0.5, scale=0.3)) for c in (*PAST_FEATURE_COLS, *E2_FEATURE_COLS)}
                rows.append({"seq_id": f"seq_{offset + s}", "track_id": f"t_{s}", "timestep": t, **feats})
        return pd.DataFrame(rows, columns=cols)

    fit_df = make_df(6, 0, separable=True)
    dev_df, val_df = make_df(3, 100), make_df(3, 200)
    fit_emb = rng.normal(size=(len(fit_df), 192)).astype(np.float16)
    fit_emb[:18] += 2.0  # reinforce separable signal on seq_0..seq_2
    dev_emb = rng.normal(size=(len(dev_df), 192)).astype(np.float16)
    val_emb = rng.normal(size=(len(val_df), 192)).astype(np.float16)

    labels = pd.DataFrame(
        [
            ("seq_0", "t_0", "cut_in", 0, 23, 23, "left", "v0.3.1"),
            ("seq_1", "t_1", "cut_in", 0, 23, 23, "left", "v0.3.1"),
            ("seq_2", "t_2", "cut_in", 0, 23, 23, "left", "v0.3.1"),
            ("seq_3", "t_3", "cut_in_ambiguous", 0, 23, 23, "left", "v0.3.1"),
        ],
        columns=LABEL_COLS,
    )
    lbl_csv = tmp_path / "labels.csv"
    labels.to_csv(lbl_csv, index=False)

    hn_csv = tmp_path / "hardneg.csv"
    pd.DataFrame([("seq_4", "t_4", 24, "crossing", 15.0)], columns=HARDNEG_COLS).to_csv(hn_csv, index=False)

    assert CutInMLP(in_dim=234)(torch.zeros(4, 234)).shape == (4,)
    folds = make_scenario_folds(fit_df["seq_id"].to_numpy(), fit_df["seq_id"].isin(["seq_0", "seq_1", "seq_2"]).to_numpy(), n_splits=3)
    for tr, va in folds:
        assert set(fit_df.iloc[tr]["seq_id"]).isdisjoint(set(fit_df.iloc[va]["seq_id"]))

    out = train_m6a_oof_and_predict(
        fit_df, fit_emb, lbl_csv,
        dev_df, dev_emb,
        val_df, val_emb,
        tmp_path / "m6a_out",
        hardneg_fit_csv=hn_csv,
        neg_ratio=2,
        seeds=(0,),
        n_folds=3,
        epochs=4,
        batch_size=16,
        device="cpu",
    )
    assert set(out) == {"oof_fit", "pred_dev", "pred_val", "metrics_json"}
    oof = pd.read_parquet(out["oof_fit"])
    assert len(oof) == len(fit_df) and oof["m6a_prob"].between(0.0, 1.0).all()
    meta = json.loads(out["metrics_json"].read_text(encoding="utf-8"))
    assert "best_epochs" in meta
    assert meta["all_best_epoch_gt_zero"] is True
