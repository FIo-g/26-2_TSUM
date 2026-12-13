from pathlib import Path

import numpy as np
import pandas as pd

from tsum.features.curvature import estimate_ego_kinematics, to_curved_lateral
from tsum.models.m4_rule import run_m4_and_roi_ablations, score_m4_windows
from tsum.schema import KAPPA_ABS_MAX, PRED_COLS, make_mock_workspace


def test_curvature_causal_and_smooth_across_roi():
    # Review Focus #1: strict causality + smooth C^inf arc across x in [0, 35] at max clip |kappa|=0.05
    t = np.arange(110) * 0.1
    R = 100.0
    theta = (15.0 / R) * t
    pose_a = np.stack([R * np.sin(theta), R * (1.0 - np.cos(theta)), theta], axis=1)
    pose_b = pose_a.copy()
    pose_b[41:, :] += 999.0
    assert estimate_ego_kinematics(pose_a, tc=40) == estimate_ego_kinematics(pose_b, tc=40)
    xs = np.linspace(0.0, 35.0, 71)
    y_arc = to_curved_lateral(xs, np.zeros_like(xs), 0.05)
    assert np.isfinite(y_arc).all()
    assert np.max(np.abs(np.diff(y_arc))) < 0.55


def test_curvature_heading_wrap_clip_and_continuity():
    theta = np.linspace(np.pi - 0.1, np.pi + 0.1, 30)
    wrapped = (theta + np.pi) % (2.0 * np.pi) - np.pi
    pose = np.stack([np.arange(30) * 1.5, np.zeros(30), wrapped], axis=1)
    _, _, kappa = estimate_ego_kinematics(pose, tc=25)
    assert np.isfinite(kappa) and abs(kappa) <= KAPPA_ABS_MAX

    # Non-finite future/partial rows handled safely; slow speed forces kappa=0
    bad_pose = pose.copy()
    bad_pose[20, :] = np.nan
    v, w, k_nan = estimate_ego_kinematics(bad_pose, tc=25)
    assert np.isfinite(v) and np.isfinite(w) and np.isfinite(k_nan)

    slow_pose = np.column_stack([np.arange(30) * 0.05, np.zeros(30), np.linspace(0.0, 0.5, 30)])
    assert estimate_ego_kinematics(slow_pose, tc=20)[2] == 0.0

    y_small = to_curved_lateral(np.array([35.0]), np.array([3.5]), 9.9e-5)
    y_large = to_curved_lateral(np.array([35.0]), np.array([3.5]), 1.01e-4)
    assert abs(float(y_small[0] - y_large[0])) < 0.01


def test_circular_lane_compensation_and_m4_suppresses_curve_fp(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    R, d_true = 100.0, -3.5
    x_rel = np.full(50, 25.0)
    y_rel = R - np.sqrt((R - d_true) ** 2 - x_rel ** 2)
    assert np.allclose(to_curved_lateral(x_rel, y_rel, 1.0 / R), d_true, atol=1e-4)
    assert np.allclose(to_curved_lateral(x_rel, -y_rel, -1.0 / R), -d_true, atol=1e-4)

    theta = np.arange(110) * 0.015
    ego_pose = np.tile(np.stack([R * np.sin(theta), R * (1.0 - np.cos(theta)), theta], axis=1), (1, 1, 1))
    alarms = score_m4_windows(
        np.stack([x_rel[:20], y_rel[:20]], axis=1)[None],
        np.stack([x_rel[20:], y_rel[20:]], axis=1)[None],
        ego_pose,
        np.array([40]),
        ws["sehyun_dir"],
    )
    assert alarms.tolist() == [0]

    # Outside BEV past_xy (>50m) must be masked to NaN before alarm_from_prediction
    far_past = np.column_stack([np.full(20, 55.0), np.linspace(3.4, 2.2, 20)])
    near_fut = np.column_stack([np.full(30, 15.0), np.linspace(2.1, 0.2, 30)])
    flat_pose = np.tile(np.column_stack([np.arange(110) * 1.5, np.zeros(110), np.zeros(110)]), (1, 1, 1))
    bev_masked = score_m4_windows(far_past[None], near_fut[None], flat_pose, np.array([40]), ws["sehyun_dir"], apply_curvature=False)
    assert bev_masked.tolist() == [0]


def test_run_m4_and_roi_ablations_emits_all_seeded_tables(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    alarm_dir = tmp_path / "alarm_val"
    alarm_dir.mkdir()
    rel_xy = np.load(ws["cache_val"] / "rel_xy.npy")
    valid = np.load(ws["cache_val"] / "valid.npy")
    # Build minimal (row, t0, slot) index for all valid slots at t0=16 (tc=35) and t0=21 (tc=40)
    idx_rows = np.array([[0, 16, 0], [0, 21, 0], [0, 16, 1], [1, 16, 0], [1, 16, 1]], dtype=np.int32)
    np.save(alarm_dir / "index.npy", idx_rows)
    n = len(idx_rows)
    fut_cut = np.stack([rel_xy[idx_rows[:, 0], idx_rows[:, 2], idx_rows[:, 1] + 20 + k] for k in range(30)], axis=1)
    np.save(alarm_dir / "pred_cv.npy", fut_cut.astype(np.float32))
    for seed in (0, 1, 2):
        np.save(alarm_dir / f"pred_e2-p25-s{seed}.npy", fut_cut.astype(np.float32))

    cfg = {
        "pbl": {
            "data_root": str(tmp_path),
            "cache_dir": str(ws["cache_root"]),
            "sehyun_dir": str(ws["sehyun_dir"]),
            "alarm_val_dir": str(alarm_dir),
        },
        "roi": {"x_min": 0.0, "x_max": 35.0, "y_abs": 8.0},
        "eval": {"seeds": [0, 1, 2]},
    }
    out = run_m4_and_roi_ablations(cfg, split="val", out_dir=tmp_path / "m4_out")
    expected_keys = {
        "m1", "m2_cv", "oracle", "oracle_curv",
        *(f"{m}_s{s}" for m in ("m3", "m3_roi", "m4", "m4_roi") for s in (0, 1, 2)),
    }
    assert set(out) == expected_keys
    for path in out.values():
        assert Path(path).is_file()
        df = pd.read_csv(path)
        assert tuple(df.columns) == PRED_COLS
        assert len(df) == n
        assert set(df["alarm"].unique()).issubset({0, 1})
    # row 1 slot 0 is far_veh at x=45m: M3+ROI and M4+ROI must suppress alarm to 0
    m3_roi = pd.read_csv(out["m3_roi_s0"])
    assert int(m3_roi.loc[m3_roi["track_id"] == "far_veh", "alarm"].iloc[0]) == 0


def test_run_m4_oracle_masks_only_invalid_or_end_and_reuses_verified_csv(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    alarm_dir = tmp_path / "alarm_val"
    alarm_dir.mkdir()
    rel_xy = np.load(ws["cache_val"] / "rel_xy.npy")
    # Put future GT x=55m (> BEV_X_MAX=50) after crossing; valid & < T so Oracle must NOT bev_obs_mask FUT
    rel_xy[0, 0, 56:66, 0] = 55.0
    np.save(ws["cache_val"] / "rel_xy.npy", rel_xy)

    idx_rows = np.array([[0, 16, 0]], dtype=np.int32)  # tc=35, t_cross=55 is step 19 in fut
    np.save(alarm_dir / "index.npy", idx_rows)
    fut_cut = np.stack([rel_xy[0, 0, 36 + k] for k in range(30)], axis=0)[None]
    np.save(alarm_dir / "pred_cv.npy", fut_cut.astype(np.float32))
    for seed in (0,):
        np.save(alarm_dir / f"pred_e2-p25-s{seed}.npy", fut_cut.astype(np.float32))

    # Place a verified existing alarm_rule_baseline.csv AND a mismatched-length alarm_gt.csv (must reject mismatch)
    pbl_score = ws["sehyun_dir"].parent
    pd.DataFrame([{"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 35, "alarm": 1}]).to_csv(
        pbl_score / "alarm_rule_baseline.csv", index=False
    )
    pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 35, "alarm": 0},
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 36, "alarm": 0},
    ]).to_csv(pbl_score / "alarm_gt.csv", index=False)

    cfg = {
        "pbl": {
            "data_root": str(tmp_path),
            "cache_dir": str(ws["cache_root"]),
            "sehyun_dir": str(ws["sehyun_dir"]),
            "alarm_val_dir": str(alarm_dir),
        },
        "roi": {"x_min": 0.0, "x_max": 35.0, "y_abs": 8.0},
        "eval": {"seeds": [0]},
    }
    out = run_m4_and_roi_ablations(cfg, split="val", out_dir=tmp_path / "m4_out")
    assert int(pd.read_csv(out["m1"])["alarm"].iloc[0]) == 1  # reused verified PBL CSV
    # Regenerated oracle (not reused mismatched 2-row CSV): FUT not masked by bev_obs_mask -> alarm == 1
    oracle_df = pd.read_csv(out["oracle"])
    assert len(oracle_df) == 1 and int(oracle_df["alarm"].iloc[0]) == 1

