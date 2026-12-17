"""Shared frozen constants, validation helpers, and offline mock workspace."""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import pickle
from typing import Any
import zipfile

import numpy as np
import pandas as pd

ROI_X_MIN: float = 0.0
ROI_X_MAX: float = 35.0
ROI_Y_ABS: float = 8.0

OBS_STEPS: int = 20
PRED_STEPS: int = 30
LABEL_FRAMES: int = 25
STAY_FRAMES: int = 10
HZ: float = 10.0
LANE_WIDTH: float = 3.5

T_CROSS_MAIN_MIN: int = 44
T_CROSS_MAIN_MAX: int = 99
T_CROSS_ALL_MIN: int = 25

CURVE_STEPS: int = 49
CURVE_DEG: float = 5.0
KAPPA_ABS_MAX: float = 0.05
BEV_X_MIN: float = 0.0
BEV_X_MAX: float = 50.0
BEV_Y_ABS: float = 15.0

LOCK_REQUIRED_KEYS: tuple[str, ...] = (
    "selected_m6",
    "target_high_recall",
    "dev_m3_recall",
    "pr_auc_env",
    "thresholds",
    "platt_calibrators",
)

MEMBER_TO_TRACK: dict[str, str] = {
    "권세현": "Track 1",
    "김영진": "Track 2",
    "김태형": "Track 3",
    "오준수": "Track 4",
    "이제원": "Track 5",
}

TRACK_OWNERSHIP: dict[str, tuple[str, ...]] = {
    "Track 1": (
        "src/tsum/labels/extract.py",
        "src/tsum/labels/split.py",
        "src/tsum/eval/error_taxonomy.py",
        "tests/test_labels.py",
        "results/tables/error_*.csv",
    ),
    "Track 2": (
        "src/tsum/features/curvature.py",
        "src/tsum/features/past_features.py",
        "src/tsum/features/past_features_v2.py",
        "src/tsum/features/e2_features.py",
        "src/tsum/models/m4_rule.py",
        "src/tsum/models/m6_mlp.py",
        "tests/test_curvature.py",
        "tests/test_past_features.py",
        "tests/test_e2_features.py",
    ),
    "Track 3": (
        "AGENTS.md",
        "CLAUDE.md",
        ".gitignore",
        "pyproject.toml",
        "configs/default.yaml",
        "src/tsum/__init__.py",
        "src/tsum/labels/__init__.py",
        "src/tsum/features/__init__.py",
        "src/tsum/models/__init__.py",
        "src/tsum/eval/__init__.py",
        "src/tsum/sota/__init__.py",
        "src/tsum/sota/simpl_adapter.py",
        "src/tsum/schema.py",
        "scripts/check_ownership.py",
        "scripts/setup_desktop_env.sh",
        "scripts/setup_simpl_env.sh",
        "scripts/check_gpu_idle.sh",
        "scripts/run_pipeline.py",
        "scripts/run_m6_v2.py",
        "scripts/run_m6_v3.py",
        "scripts/run_simpl_benchmark.py",
        "tests/test_schema.py",
        "tests/test_simpl_benchmark.py",
        "results/tables/opensource_*.csv",
        "results/tables/opensource_*.md",
        "results/figures/opensource_*",
    ),
    "Track 4": (
        "src/tsum/models/m5_lgbm.py",
        "src/tsum/models/m6_stack.py",
        "src/tsum/models/m6_v2.py",
        "src/tsum/models/m6_v3.py",
        "src/tsum/eval/metrics_adapter.py",
        "src/tsum/eval/pr_curve.py",
        "src/tsum/eval/operating_point.py",
        "src/tsum/eval/temporal_smooth.py",
        "tests/test_eval.py",
        "tests/test_m6_v2.py",
        "tests/test_m6_v3.py",
        "results/tables/model_*.csv",
        "results/tables/model_*.md",
        "results/tables/stationary_fp_audit.*",
        "results/figures/pr_curves*",
        "results/figures/fp_comparison*",
    ),
    "Track 5": (
        "src/tsum/webapp_export.py",
        "src/tsum/eval/case_plots.py",
        "webapp/index.html",
        "webapp/app.js",
        "webapp/style.css",
        "tests/test_webapp_export.py",
        "results/figures/cases/",
        "results/figures/cases_v2/",
        "results/figures/cases_v3/",
    ),
}

LABEL_COLS: tuple[str, ...] = (
    "seq_id", "track_id", "event_type", "t_start_idx",
    "t_cross_idx", "t_end_idx", "side", "rule_version",
)
HARDNEG_COLS: tuple[str, ...] = ("seq_id", "track_id", "t_cross_idx", "reason", "x_at_cross")
EXCLUDE_COLS: tuple[str, ...] = ("seq_id", "track_id", "reason")
PRED_COLS: tuple[str, ...] = ("seq_id", "track_id", "timestep", "alarm")
PROB_COLS: tuple[str, ...] = ("seq_id", "track_id", "timestep", "prob", "alarm")
KEY_COLS: tuple[str, ...] = ("seq_id", "track_id", "timestep")

PAST_FEATURE_COLS: tuple[str, ...] = (
    "x_tc", "y_tc", "abs_y_tc", "y_curv_tc", "abs_y_curv_tc", "dist_to_bound_curv",
    "v_lat_app_05", "v_lat_app_10", "v_lat_app_20",
    "v_lat_app_curv_05", "v_lat_app_curv_10", "v_lat_app_curv_20",
    "vx_rel_10", "ax_rel_20", "ay_lat_curv_20",
    "approach_frac_10", "approach_frac_20", "rebound_delta",
    "lat_sign_reversed", "steps_since_reversal", "ttc_curv",
    "v_ego", "omega_ego", "kappa_ego", "obs_valid_count", "recent_gap_05",
)

PAST_V2_EXTRA_COLS: tuple[str, ...] = (
    # Group 1: world-frame absolute speed, stationary cues, relative heading (6)
    "v_abs_05", "v_abs_10", "v_abs_20",
    "net_disp_world_10", "v_ratio_ego", "heading_toward_ego_sin",
    # Group 2: map-free surrounding neighbor flow (8)
    "nbr_count_moving", "nbr_same_side_count",
    "nbr_med_vy_10", "nbr_med_vy_curv_10",
    "target_vs_nbr_vy_app_10", "target_vs_nbr_vy_curv_app_10",
    "nbr_med_rel_heading", "target_vs_nbr_heading_inward",
    # Group 3: multi-scale causal ego curvature (3)
    "kappa_ego_05", "kappa_ego_20", "dkappa_scale_diff",
)

PAST_V2_FEATURE_COLS: tuple[str, ...] = (*PAST_FEATURE_COLS, *PAST_V2_EXTRA_COLS)

E2_FEATURE_COLS: tuple[str, ...] = (
    "min_abs_y_curv_pred", "min_dist_to_bound_pred", "t_cross_pred", "x_at_cross_pred",
    "stay_ratio_after_cross", "y_curv_pred_1s", "y_curv_pred_2s", "y_curv_pred_25s",
    "y_curv_pred_3s", "lat_shift_e2_25s", "e2_cv_y_diff_25s", "e2_cv_y_diff_3s",
    "e2_rule_alarm_vote", "seed_std_1s", "seed_std_2s", "seed_std_3s",
)

ERROR_TAXONOMY_COLS: tuple[str, ...] = ("category", "subset", "count", "share_pct")
ERROR_CASE_COLS: tuple[str, ...] = (
    "case_type", "seq_id", "track_id", "t_cross_idx", "m3_alarm_count", "m6_max_prob", "note",
)
WEBAPP_BUNDLE_REQUIRED_KEYS: tuple[str, ...] = ("meta", "scenarios")
AV2_ATTRIBUTION: str = "Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0"

_TYPE_NAMES: list[str] = [
    "vehicle", "pedestrian", "motorcyclist", "cyclist", "bus",
    "static", "background", "construction", "riderless_bicycle", "unknown",
]


def roi_mask(
    x_tc: Any,
    y_tc: Any,
    valid_tc: Any,
    *,
    x_min: float = ROI_X_MIN,
    x_max: float = ROI_X_MAX,
    y_abs: float = ROI_Y_ABS,
) -> np.ndarray:
    """Return boolean mask for valid actors inside the Stage-1 ROI gate."""
    x = np.asarray(x_tc, dtype=np.float64)
    y = np.asarray(y_tc, dtype=np.float64)
    valid = np.asarray(valid_tc, dtype=bool)
    return (
        valid
        & np.isfinite(x)
        & np.isfinite(y)
        & (x >= float(x_min))
        & (x <= float(x_max))
        & (np.abs(y) <= float(y_abs))
    )


def bev_obs_mask(xy: Any, valid: Any) -> np.ndarray:
    """Return boolean mask matching PBL `bevtraj.index.obs_mask` (0 <= x <= 50, |y| <= 15)."""
    arr = np.asarray(xy, dtype=np.float64)
    return roi_mask(
        arr[..., 0], arr[..., 1], valid,
        x_min=BEV_X_MIN, x_max=BEV_X_MAX, y_abs=BEV_Y_ABS,
    )


def validate_dev_selection_lock(data: dict[str, Any]) -> dict[str, Any]:
    """Validate frozen `dev_selection_lock.json` contract before `val_freeze`."""
    if not isinstance(data, dict):
        raise ValueError("dev_selection_lock must be a JSON object")
    missing = [k for k in LOCK_REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"dev_selection_lock missing required keys: {missing}")
    selected = data["selected_m6"]
    if selected not in {"m6a", "m6b"}:
        raise ValueError(f"Invalid selected_m6: {selected!r}")
    for key, lo, hi in (("target_high_recall", 0.80, 1.0), ("dev_m3_recall", 0.0, 1.0)):
        val = data[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Invalid {key}: {val!r}")
        if not (lo <= float(val) <= hi):
            raise ValueError(f"{key} out of [{lo}, {hi}]: {val!r}")
    thresholds = data["thresholds"]
    if not isinstance(thresholds, dict) or selected not in thresholds:
        raise ValueError(f"thresholds missing selected_m6 '{selected}'")
    for m_key, ops in thresholds.items():
        if not isinstance(ops, dict):
            raise ValueError(f"Invalid thresholds entry for '{m_key}'")
        for op_key in ("op_high_recall", "op_balanced"):
            if op_key not in ops:
                raise ValueError(f"thresholds['{m_key}'] missing '{op_key}'")
            tval = ops[op_key]
            if isinstance(tval, bool) or not isinstance(tval, (int, float)) or not math.isfinite(float(tval)):
                raise ValueError(f"Invalid threshold for '{m_key}.{op_key}': {tval!r}")
    calibrators = data["platt_calibrators"]
    if not isinstance(calibrators, dict):
        raise ValueError("platt_calibrators must be a mapping")
    for m_key, cal in calibrators.items():
        if not isinstance(cal, dict) or "a" not in cal or "b" not in cal:
            raise ValueError(f"Invalid platt_calibrators entry for '{m_key}'")
        a, b = cal["a"], cal["b"]
        if (
            isinstance(a, bool) or isinstance(b, bool)
            or not isinstance(a, (int, float)) or not isinstance(b, (int, float))
            or not (math.isfinite(float(a)) and math.isfinite(float(b)) and float(a) > 0.0)
        ):
            raise ValueError(f"Invalid platt calibrator (requires finite a > 0, b) for '{m_key}': {cal!r}")
    return data


def validate_dev_selection_lock_v2(data: dict[str, Any]) -> dict[str, Any]:
    """Validate frozen `dev_selection_lock_v2.json` contract before `val_freeze_v2`."""
    if not isinstance(data, dict):
        raise ValueError("dev_selection_lock_v2 must be a JSON object")
    req_top = ("target_high_recall", "dev_m3_recall", "v1_m6_dev_pr_auc", "promotion_passed", "models")
    missing = [k for k in req_top if k not in data]
    if missing:
        raise ValueError(f"dev_selection_lock_v2 missing required keys: {missing}")
    if not isinstance(data["promotion_passed"], bool):
        raise ValueError(f"promotion_passed must be bool, got {data['promotion_passed']!r}")
    for key, lo, hi in (("target_high_recall", 0.80, 1.0), ("dev_m3_recall", 0.0, 1.0), ("v1_m6_dev_pr_auc", 0.0, 1.0)):
        val = data[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Invalid {key}: {val!r}")
        if not (lo <= float(val) <= hi):
            raise ValueError(f"{key} out of [{lo}, {hi}]: {val!r}")
    models = data["models"]
    if not isinstance(models, dict) or not {"m5_v2", "m6b_v2"}.issubset(models):
        raise ValueError("dev_selection_lock_v2['models'] must include 'm5_v2' and 'm6b_v2'")
    for m_key, entry in models.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid entry for model '{m_key}'")
        for req_k in (
            "regime", "num_leaves", "ema_alpha", "dev_pr_auc_env",
            "dev_curve_pr_auc_env", "dev_lead_mean", "thresholds", "platt_calibrator",
        ):
            if req_k not in entry:
                raise ValueError(f"Model '{m_key}' missing required key '{req_k}'")
        if entry["regime"] not in {"A", "B"}:
            raise ValueError(f"Model '{m_key}' invalid regime: {entry['regime']!r}")
        alpha = entry["ema_alpha"]
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"Model '{m_key}' invalid ema_alpha: {alpha!r}")
        th = entry["thresholds"]
        if not isinstance(th, dict) or not {"op_high_recall", "op_balanced"}.issubset(th):
            raise ValueError(f"Model '{m_key}' invalid thresholds: {th!r}")
        for op_k in ("op_high_recall", "op_balanced"):
            tv = th[op_k]
            if isinstance(tv, bool) or not isinstance(tv, (int, float)) or not math.isfinite(float(tv)):
                raise ValueError(f"Model '{m_key}' invalid threshold {op_k}: {tv!r}")
        cal = entry["platt_calibrator"]
        if not isinstance(cal, dict) or "a" not in cal or "b" not in cal:
            raise ValueError(f"Model '{m_key}' invalid platt_calibrator: {cal!r}")
        a, b = cal["a"], cal["b"]
        if (
            isinstance(a, bool) or isinstance(b, bool)
            or not isinstance(a, (int, float)) or not isinstance(b, (int, float))
            or not (math.isfinite(float(a)) and math.isfinite(float(b)) and float(a) > 0.0)
        ):
            raise ValueError(f"Model '{m_key}' invalid platt params (need finite a > 0, b): {cal!r}")
    return data


def validate_dev_selection_lock_v3(data: dict[str, Any]) -> dict[str, Any]:
    """Validate frozen `dev_selection_lock_v3.json` contract before `val_freeze_v3`."""
    if not isinstance(data, dict):
        raise ValueError("dev_selection_lock_v3 must be a JSON object")
    req_top = ("target_high_recall", "dev_m3_recall", "v2_m6_dev_pr_auc", "promotion_passed", "models")
    missing = [k for k in req_top if k not in data]
    if missing:
        raise ValueError(f"dev_selection_lock_v3 missing required keys: {missing}")
    if not isinstance(data["promotion_passed"], bool):
        raise ValueError(f"promotion_passed must be bool, got {data['promotion_passed']!r}")
    for key, lo, hi in (("target_high_recall", 0.80, 1.0), ("dev_m3_recall", 0.0, 1.0), ("v2_m6_dev_pr_auc", 0.0, 1.0)):
        val = data[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Invalid {key}: {val!r}")
        if not (lo <= float(val) <= hi):
            raise ValueError(f"{key} out of [{lo}, {hi}]: {val!r}")
    models = data["models"]
    if not isinstance(models, dict) or not {"m6a_v2", "lgbm_v3", "hgb_v3", "m6_v3"}.issubset(models):
        raise ValueError("dev_selection_lock_v3['models'] must include m6a_v2, lgbm_v3, hgb_v3, m6_v3")
    for m_key, entry in models.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid entry for model '{m_key}'")
        for req_k in ("dev_pr_auc_env", "dev_curve_pr_auc_env", "dev_lead_mean", "thresholds", "platt_calibrator"):
            if req_k not in entry:
                raise ValueError(f"Model '{m_key}' missing required key '{req_k}'")
        th = entry["thresholds"]
        if not isinstance(th, dict) or not {"op_high_recall", "op_balanced"}.issubset(th):
            raise ValueError(f"Model '{m_key}' invalid thresholds: {th!r}")
        for op_k in ("op_high_recall", "op_balanced"):
            tv = th[op_k]
            if isinstance(tv, bool) or not isinstance(tv, (int, float)) or not math.isfinite(float(tv)):
                raise ValueError(f"Model '{m_key}' invalid threshold {op_k}: {tv!r}")
        cal = entry["platt_calibrator"]
        a, b = cal.get("a"), cal.get("b")
        if (
            isinstance(a, bool) or isinstance(b, bool)
            or not isinstance(a, (int, float)) or not isinstance(b, (int, float))
            or not (math.isfinite(float(a)) and math.isfinite(float(b)) and float(a) > 0.0)
        ):
            raise ValueError(f"Model '{m_key}' invalid platt params: {cal!r}")
    w = models["m6_v3"].get("stack_weights")
    if not isinstance(w, dict) or not {"lgbm", "hgb", "mlp"}.issubset(w):
        raise ValueError(f"m6_v3 missing stack_weights: {w!r}")
    return data


def validate_dataframe(df: pd.DataFrame, required_cols: Sequence[str], name: str) -> None:
    """Raise ValueError naming `name` and missing columns when validation fails."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _cutin_y(t_total: int = 110, t_cross: int = 55) -> np.ndarray:
    t_start = max(0, t_cross - 25)
    t_end = min(t_total - 1, t_cross + 15)
    y = np.full(t_total, 0.3, dtype=np.float32)
    y[:t_start] = 3.2
    y[t_start:t_cross + 1] = np.linspace(3.2, 1.75, t_cross - t_start + 1, dtype=np.float32)
    if t_end > t_cross:
        y[t_cross + 1:t_end + 1] = np.linspace(1.65, 0.3, t_end - t_cross, dtype=np.float32)
    return y


def _crossed_through_y(t_total: int = 110, t_cross: int = 55) -> np.ndarray:
    y = np.full(t_total, 2.4, dtype=np.float32)
    t_start = max(0, t_cross - 25)
    y[:t_start] = -2.4
    if t_cross > t_start:
        y[t_start:t_cross] = np.linspace(-2.4, -1.8, t_cross - t_start, dtype=np.float32)
    t_exit = min(t_total - 1, t_cross + 9)
    if t_exit > t_cross:
        y[t_cross:t_exit + 1] = np.linspace(-1.4, 2.4, t_exit - t_cross + 1, dtype=np.float32)
    else:
        y[t_cross] = -1.4
    return y


def _ego_trajectory(t_total: int, curved: bool) -> np.ndarray:
    t = np.arange(t_total, dtype=np.float64)
    if not curved:
        return np.column_stack([t * 1.5, np.zeros(t_total), np.zeros(t_total)])
    radius = 250.0
    theta = t * 0.004  # >= 5 deg turn over 5s (50 steps)
    return np.column_stack([radius * np.sin(theta), radius * (1.0 - np.cos(theta)), theta])


def _write_shard(
    shard_dir: Path,
    seq_ids: list[str],
    rel_xy: np.ndarray,
    valid: np.ndarray,
    agent_meta: np.ndarray,
    ego_pose: np.ndarray,
    track_rows: list[tuple[int, int, str]],
    source: str = "av2mf",
) -> Path:
    shard_dir.mkdir(parents=True, exist_ok=True)
    np.save(shard_dir / "rel_xy.npy", rel_xy)
    np.save(shard_dir / "valid.npy", valid)
    np.save(shard_dir / "agent_meta.npy", agent_meta)
    np.save(shard_dir / "ego_pose.npy", ego_pose)
    pd.DataFrame({"row": np.arange(len(seq_ids), dtype=np.int32), "seq_id": seq_ids}).astype(
        {"seq_id": "string"}
    ).to_parquet(shard_dir / "seq_ids.parquet", index=False)
    pd.DataFrame(track_rows, columns=["row", "slot", "track_id"]).astype(
        {"row": "int32", "slot": "int16", "track_id": "string"}
    ).to_parquet(shard_dir / "track_ids.parquet", index=False)
    meta = {
        "S": int(rel_xy.shape[0]),
        "A": int(rel_xy.shape[1]),
        "T": int(rel_xy.shape[2]),
        "source": source,
        "type_names": _TYPE_NAMES,
    }
    (shard_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return shard_dir


def _build_shard_arrays(
    seq_ids: list[str],
    shard_name: str,
    n_slots: int = 8,
    n_steps: int = 110,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, str]]]:
    n_seq = len(seq_ids)
    rel_xy = np.zeros((n_seq, n_slots, n_steps, 2), dtype=np.float32)
    valid = np.zeros((n_seq, n_slots, n_steps), dtype=bool)
    agent_meta = np.full((n_seq, n_slots, 2), -1, dtype=np.int8)
    ego_pose = np.zeros((n_seq, n_steps, 3), dtype=np.float64)
    track_rows: list[tuple[int, int, str]] = []

    def put(row: int, slot: int, track_id: str, x_vals: Any, y_vals: Any, cat: int = 2) -> None:
        rel_xy[row, slot, :, 0] = x_vals
        rel_xy[row, slot, :, 1] = y_vals
        valid[row, slot, :] = True
        agent_meta[row, slot] = (0, cat)
        track_rows.append((row, slot, track_id))

    for s_idx in range(n_seq):
        ego_pose[s_idx] = _ego_trajectory(n_steps, curved=(s_idx >= 2))
        if shard_name == "val":
            if s_idx == 0:
                put(0, 0, "cutin_veh", 15.0, _cutin_y(n_steps, t_cross=55))
                put(0, 1, "encroach_veh", 18.0, _crossed_through_y(n_steps, t_cross=48))
            elif s_idx == 1:
                put(1, 0, "far_veh", 45.0, 0.0)
                put(1, 1, "hn_veh", 15.0, _crossed_through_y(n_steps, t_cross=55))
            else:
                put(s_idx, 0, f"curve_veh_{s_idx}", 20.0, -3.5)
        elif shard_name == "train-0" and s_idx == 0:
            put(0, 0, "cutin_veh", 15.0, _cutin_y(n_steps, t_cross=55))
            put(0, 1, "hn_veh", 15.0, _crossed_through_y(n_steps, t_cross=55))
        elif shard_name == "train-3" and s_idx == 0:
            put(0, 0, "early_cutin_veh", 15.0, _cutin_y(n_steps, t_cross=35))
            put(0, 1, "cutin_veh", 15.0, _cutin_y(n_steps, t_cross=55))
        else:
            put(s_idx, 0, f"bg_veh_{s_idx}", 20.0, -3.5)

    return rel_xy, valid, agent_meta, ego_pose, track_rows


def _write_av2_scenario(
    out_dir: Path,
    seq_id: str,
    rel_xy_row: np.ndarray,
    valid_row: np.ndarray,
    agent_meta_row: np.ndarray,
    ego_pose_row: np.ndarray,
    tracks_for_row: list[tuple[int, str]],
) -> None:
    scen_dir = out_dir / seq_id
    scen_dir.mkdir(parents=True, exist_ok=True)
    n_steps = ego_pose_row.shape[0]
    timesteps = np.arange(n_steps, dtype=np.int64)
    av_vx = np.gradient(ego_pose_row[:, 0]) * HZ if n_steps > 1 else np.zeros(n_steps, dtype=np.float64)
    av_vy = np.gradient(ego_pose_row[:, 1]) * HZ if n_steps > 1 else np.zeros(n_steps, dtype=np.float64)
    frames = [
        pd.DataFrame({
            "scenario_id": seq_id,
            "track_id": "AV",
            "object_type": "vehicle",
            "object_category": 3,
            "timestep": timesteps,
            "position_x": ego_pose_row[:, 0],
            "position_y": ego_pose_row[:, 1],
            "velocity_x": av_vx,
            "velocity_y": av_vy,
            "heading": ego_pose_row[:, 2],
        })
    ]
    cos_h = np.cos(ego_pose_row[:, 2])
    sin_h = np.sin(ego_pose_row[:, 2])
    for slot, track_id in tracks_for_row:
        mask = valid_row[slot]
        if not mask.any():
            continue
        rx = rel_xy_row[slot, mask, 0].astype(np.float64)
        ry = rel_xy_row[slot, mask, 1].astype(np.float64)
        px = ego_pose_row[mask, 0] + cos_h[mask] * rx - sin_h[mask] * ry
        py = ego_pose_row[mask, 1] + sin_h[mask] * rx + cos_h[mask] * ry
        dx = np.gradient(px) if len(px) > 1 else np.ones_like(px)
        dy = np.gradient(py) if len(py) > 1 else np.zeros_like(py)
        vx = (np.gradient(px) * HZ) if len(px) > 1 else np.zeros_like(px)
        vy = (np.gradient(py) * HZ) if len(py) > 1 else np.zeros_like(py)
        frames.append(
            pd.DataFrame({
                "scenario_id": seq_id,
                "track_id": track_id,
                "object_type": _TYPE_NAMES[int(agent_meta_row[slot, 0])],
                "object_category": int(agent_meta_row[slot, 1]),
                "timestep": timesteps[mask],
                "position_x": px,
                "position_y": py,
                "velocity_x": vx,
                "velocity_y": vy,
                "heading": np.arctan2(dy, dx),
            })
        )
    pd.concat(frames, ignore_index=True).to_parquet(scen_dir / f"scenario_{seq_id}.parquet", index=False)
    xs = range(-45, 260, 5)
    map_data = {
        "lane_segments": {
            "ego_lane": {
                "id": "ego_lane",
                "lane_type": "VEHICLE",
                "is_intersection": False,
                "centerline": [{"x": float(x), "y": 0.0} for x in xs],
                "left_lane_boundary": [{"x": float(x), "y": 1.75} for x in xs],
                "right_lane_boundary": [{"x": float(x), "y": -1.75} for x in xs],
                "successors": [],
                "predecessors": [],
            }
        }
    }
    (scen_dir / f"log_map_archive_{seq_id}.json").write_text(json.dumps(map_data), encoding="utf-8")


def _write_sehyun_mock(sehyun_dir: Path) -> None:
    sehyun_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "common.py": _MOCK_COMMON_PY,
        "rules.py": _MOCK_RULES_PY,
        "av2_lanes.py": _MOCK_AV2_LANES_PY,
        "baseline.py": _MOCK_BASELINE_PY,
        "metrics.py": _MOCK_METRICS_PY,
    }
    for fname, body in files.items():
        (sehyun_dir / fname).write_text(body, encoding="utf-8")


def make_mock_workspace(root: Path, n_seqs: int = 8) -> dict[str, Path]:
    """Build an isolated synthetic workspace with shards, AV2 scenarios, labels, and sehyun_1130 mocks.

    Note: `.ckpt` files under `runs/e2-p25-s{0,1,2}/checkpoints/best.ckpt` are offline
    `torch.load`-readable ZIP metadata placeholders without tensor weights.
    """
    root = Path(root)
    n_seq = max(int(n_seqs), 2)
    cache_root = root / "cache"
    av2_val = root / "av2" / "mf" / "val"
    sehyun_dir = root / "sehyun_1130"
    labels_train_dir = root / "labels_train"
    excludes_dir = labels_train_dir / "excludes"
    excludes_dir.mkdir(parents=True, exist_ok=True)

    shard_prefixes = {
        "train-0": "0000",
        "train-1": "1000",
        "train-2": "2000",
        "train-3": "3000",
        "val": "val",
    }
    val_payload: tuple[Any, ...] | None = None
    val_seq_ids: list[str] = []

    for shard_name, prefix in shard_prefixes.items():
        seq_ids = [f"{prefix}_{i:04d}" for i in range(n_seq)]
        rel_xy, valid, agent_meta, ego_pose, track_rows = _build_shard_arrays(seq_ids, shard_name)
        _write_shard(cache_root / shard_name, seq_ids, rel_xy, valid, agent_meta, ego_pose, track_rows)
        if shard_name == "val":
            val_seq_ids = seq_ids
            val_payload = (rel_xy, valid, agent_meta, ego_pose, track_rows)

    cutin_seq_id = val_seq_ids[0]
    hardneg_seq_id = val_seq_ids[1]
    assert val_payload is not None
    rel_xy, valid, agent_meta, ego_pose, track_rows = val_payload
    for row_idx, seq_id in ((0, cutin_seq_id), (1, hardneg_seq_id)):
        row_tracks = [(slot, tid) for r, slot, tid in track_rows if r == row_idx]
        _write_av2_scenario(av2_val, seq_id, rel_xy[row_idx], valid[row_idx], agent_meta[row_idx], ego_pose[row_idx], row_tracks)

    pd.DataFrame(
        [
            ("0000_0000", "cutin_veh", "cut_in", 30, 55, 55, "left", "v0.3.1"),
            ("3000_0000", "early_cutin_veh", "cut_in", 10, 35, 35, "left", "v0.3.1"),
            ("3000_0000", "cutin_veh", "cut_in", 30, 55, 55, "left", "v0.3.1"),
        ],
        columns=LABEL_COLS,
    ).to_csv(labels_train_dir / "labels_v0.3.1.csv", index=False)

    pd.DataFrame(
        [("0000_0000", "hn_veh", 55, "crossing", 15.0)],
        columns=HARDNEG_COLS,
    ).to_csv(labels_train_dir / "hard_negatives.csv", index=False)

    pd.DataFrame(
        [("3000_0000", "early_cutin_veh", "t_cross_lt_44")],
        columns=EXCLUDE_COLS,
    ).to_csv(excludes_dir / "t_cross_44미만.csv", index=False)

    val_labels_csv = sehyun_dir / "labels_v0.3.1.csv"
    val_hardneg_csv = sehyun_dir / "어려운음성목록.csv"
    _write_sehyun_mock(sehyun_dir)
    pd.DataFrame(
        [(cutin_seq_id, "cutin_veh", "cut_in", 30, 55, 55, "left", "v0.3.1")],
        columns=LABEL_COLS,
    ).to_csv(val_labels_csv, index=False)
    pd.DataFrame(
        [
            (cutin_seq_id, "encroach_veh", 48, "crossing", 18.0),
            (hardneg_seq_id, "hn_veh", 55, "crossing", 15.0),
        ],
        columns=HARDNEG_COLS,
    ).to_csv(val_hardneg_csv, index=False)

    for seed in (0, 1, 2):
        ckpt = root / f"runs/e2-p25-s{seed}/checkpoints/best.ckpt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "TrajModel",
            "seed": seed,
            "d_model": 192,
            "pytorch-lightning_version": "2.0.0",
            "epoch": 0,
            "global_step": 0,
            "hyper_parameters": {
                "cfg": {
                    "window": {"obs_steps": OBS_STEPS, "pred_steps": PRED_STEPS},
                    "frozen": {"cv_fit_steps": 10},
                    "model": {"d_model": 192},
                }
            },
            "state_dict": {},
        }
        with zipfile.ZipFile(ckpt, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("archive/data.pkl", pickle.dumps(payload, protocol=2))
            zf.writestr("archive/version", b"3\n")
            zf.writestr("archive/byteorder", b"little")

    return {
        "cache_val": cache_root / "val",
        "cache_root": cache_root,
        "av2_val": av2_val,
        "sehyun_dir": sehyun_dir,
        "labels_train_dir": labels_train_dir,
        "val_labels_csv": val_labels_csv,
        "val_hardneg_csv": val_hardneg_csv,
        "cutin_seq_id": cutin_seq_id,  # type: ignore[dict-item]
        "hardneg_seq_id": hardneg_seq_id,  # type: ignore[dict-item]
    }


_MOCK_COMMON_PY = r'''"""Mock sehyun_1130 common parsing and validation helpers."""
import csv
import math
import re


class InputError(ValueError):
    """Input validation error."""


FRAME_MIN, FRAME_MAX = 0, 109
_INT_WITH_ZERO_DECIMALS = re.compile(r"^(-?\d+)(?:\.0+)?$")
_ALARM = re.compile(r"^([01])(?:\.0+)?$")


def read_csv(path, required, name):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = [c for c in required if c not in fields]
        if missing:
            raise InputError(f"{name}: missing columns {missing}. present: {fields}")
        return list(reader)


def check_columns(rows, required, name):
    if rows:
        missing = [c for c in required if c not in rows[0]]
        if missing:
            raise InputError(f"{name}: missing columns {missing}. present: {list(rows[0].keys())}")
    for i, r in enumerate(rows, start=2):
        empty = [c for c in required if r.get(c) is None]
        if empty:
            raise InputError(f"{name} row {i}: missing values for {empty}")


def parse_id(value, where, name):
    s = "" if value is None else str(value).strip()
    if not s:
        raise InputError(f"{where}: {name} is empty")
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    return m.group(1) if m else s


def normalize_id(value):
    s = str(value).strip()
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    return m.group(1) if m else s


def parse_frame(value, where, name="timestep"):
    s = "" if value is None else str(value).strip()
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    if not m:
        raise InputError(f"{where}: {name} must be int ({value!r})")
    t = int(m.group(1))
    if not FRAME_MIN <= t <= FRAME_MAX:
        raise InputError(f"{where}: {name} out of range [{FRAME_MIN}, {FRAME_MAX}] ({t})")
    return t


def parse_float(value, where, name):
    try:
        f = float(str(value).strip())
    except (TypeError, ValueError):
        raise InputError(f"{where}: {name} is not float ({value!r})")
    if not math.isfinite(f):
        raise InputError(f"{where}: {name} is non-finite ({value!r})")
    return f


def parse_alarm(value, where):
    s = "" if value is None else str(value).strip()
    m = _ALARM.match(s)
    if not m:
        raise InputError(f"{where}: alarm must be 0 or 1 ({value!r})")
    return int(m.group(1))
'''

_MOCK_RULES_PY = r'''"""Offline sehyun_1130 compatible cut-in rule labeler and alarm function."""
from __future__ import annotations

import numpy as np

RULE_VERSION = "v0.3.1"

FPS = 10
LABEL_FRAMES = 25
STAY_FRAMES = 10
MAX_GAP = 4
X_MIN, X_MAX = 0.0, 30.0
DEFAULT_W = 3.5
T_CROSS_MIN, T_CROSS_MAX = 25, 99
EGO_LC_MARGIN = 20
MAX_D_STEP = 0.8
MIN_LATERAL = 0.5
MIN_SPEED = 1.0
MAX_CROSS_ANGLE = np.deg2rad(45)
Y_MAX = 8.0
W_MAX = 4.4
EXCLUDE_INTERSECTION = False
EPS = 1e-6


def _max_missing_run(valid: np.ndarray) -> int:
    run = best = 0
    for v in valid:
        run = 0 if v else run + 1
        best = max(best, run)
    return best


def find_crossings(d: np.ndarray, w: np.ndarray) -> list[int]:
    valid = np.isfinite(d) & np.isfinite(w)
    idx = np.flatnonzero(valid)
    out = []
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a - 1 > MAX_GAP:
            continue
        if abs(d[a]) > w[a] / 2 and abs(d[b]) <= w[b] / 2:
            out.append(int(b))
    return out


def classify_crossing(x, d, w, t, n_before=LABEL_FRAMES, n_after=STAY_FRAMES, lat=None):
    n = len(d)
    lo, hi = t - n_before, t + n_after
    if lo < 0 or hi >= n:
        return None, None, "window_out_of_range"
    valid = np.isfinite(d) & np.isfinite(w)
    if _max_missing_run(valid[lo:hi + 1]) > MAX_GAP:
        return None, None, "track_gap"

    win = np.arange(lo, hi + 1)
    win = win[valid[win]]
    if len(win) > 1 and np.max(np.abs(np.diff(d[win])) / np.diff(win)) > MAX_D_STEP + EPS:
        return None, None, "lane_reference_jump"

    before = np.arange(lo, t)
    before = before[valid[before]]
    if len(before) == 0:
        return None, None, "window_out_of_range"
    side_sign = np.sign(d[before[-1]])
    side = "left" if side_sign > 0 else "right"

    ad, hw = np.abs(d[before]), w[before] / 2
    if not (np.all(ad > hw) and np.all(ad < 3 * hw) and np.all(np.sign(d[before]) == side_sign)):
        return None, side, "not_from_adjacent_lane"
    lv = d if lat is None else lat
    if not (np.isfinite(lv[before[0]]) and np.isfinite(lv[t])) or side_sign * (lv[before[0]] - lv[t]) < MIN_LATERAL - EPS:
        return None, side, "no_lateral_motion"

    if not (np.isfinite(x[t]) and X_MIN <= x[t] <= X_MAX):
        return None, side, "out_of_x_range"

    after = np.arange(t, hi + 1)
    after = after[valid[after]]
    if np.all(np.abs(d[after]) <= w[after] / 2):
        return "cut_in", side, "ok"
    if np.any((np.abs(d[after]) > w[after] / 2) & (np.sign(d[after]) == -side_sign)):
        return None, side, "crossed_through"
    return "cut_in_ambiguous", side, "left_within_1s"


def label_track(x, d, w, ego_lane_change=None, opposite=None, speed=None, angle=None, y=None, inter=None, lat=None):
    events, rejected = [], []
    for t in find_crossings(d, w):
        if not (T_CROSS_MIN <= t <= T_CROSS_MAX):
            rejected.append((t, "t_cross_out_of_range"))
            continue
        if ego_lane_change is not None and np.any(ego_lane_change[t:t + STAY_FRAMES + 1]):
            rejected.append((t, "ego_lane_change"))
            continue
        if opposite is not None and opposite[t]:
            rejected.append((t, "opposite_direction"))
            continue
        if angle is not None and np.isfinite(angle[t]) and angle[t] > MAX_CROSS_ANGLE:
            rejected.append((t, "crossing_traffic"))
            continue
        if speed is not None and np.isfinite(speed[t]) and speed[t] < MIN_SPEED:
            rejected.append((t, "stationary"))
            continue
        if Y_MAX is not None and y is not None and np.isfinite(y[t]) and abs(y[t]) > Y_MAX + EPS:
            rejected.append((t, "far_sideways"))
            continue
        if W_MAX is not None and np.isfinite(w[t]) and w[t] > W_MAX + EPS:
            rejected.append((t, "lane_too_wide"))
            continue
        if EXCLUDE_INTERSECTION and inter is not None and inter[t]:
            rejected.append((t, "in_intersection"))
            continue
        ev, side, reason = classify_crossing(x, d, w, t, lat=lat)
        if ev is None:
            rejected.append((t, reason))
        else:
            events.append((ev, t, side))
    return events, rejected


def alarm_from_prediction(past_xy, future_xy, w=DEFAULT_W, horizon=LABEL_FRAMES):
    xy = np.vstack([np.asarray(past_xy, float), np.asarray(future_xy, float)])
    x, d = xy[:, 0], xy[:, 1]
    ww = np.full(len(d), float(w))
    now = len(past_xy) - 1
    for t in find_crossings(d, ww):
        if t < now or t - now > horizon:
            continue
        n_before = min(LABEL_FRAMES, t)
        n_after = min(STAY_FRAMES, len(d) - 1 - t)
        ev, _, _ = classify_crossing(x, d, ww, t, n_before=n_before, n_after=n_after)
        if ev == "cut_in":
            return 1
    return 0
'''

_MOCK_AV2_LANES_PY = r'''"""Offline sehyun_1130 compatible lane-corridor projection."""
from __future__ import annotations

import json
import numpy as np

BACK_M, AHEAD_M = 40.0, 60.0
MAX_HEADING_DIFF = np.deg2rad(60)


def _poly(pts):
    return np.array([[p["x"], p["y"]] for p in pts], float)


def _seglen(a):
    return float(np.sum(np.linalg.norm(np.diff(a, axis=0), axis=1))) if len(a) > 1 else 0.0


def _point_in_poly(p, poly):
    x, y = p
    xs, ys = poly[:, 0], poly[:, 1]
    xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (ys2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = xs + (y - ys) * (xs2 - xs) / (ys2 - ys)
    return bool(np.sum(cond & (x < xint)) % 2)


def _dist_to_polyline(p, line):
    a, b = line[:-1], line[1:]
    ab = b - a
    L2 = np.sum(ab * ab, axis=1)
    L2[L2 == 0] = 1e-9
    u = np.clip(np.sum((p - a) * ab, axis=1) / L2, 0, 1)
    proj = a + u[:, None] * ab
    return float(np.min(np.linalg.norm(p - proj, axis=1)))


class LaneMap:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        self.segs = {}
        for s in m["lane_segments"].values():
            if s.get("lane_type") not in ("VEHICLE", "BUS"):
                continue
            c, lb, rb = _poly(s["centerline"]), _poly(s["left_lane_boundary"]), _poly(s["right_lane_boundary"])
            hl = np.array([_dist_to_polyline(p, lb) for p in c])
            hr = np.array([_dist_to_polyline(p, rb) for p in c])
            self.segs[s["id"]] = dict(
                id=s["id"], center=c, left=lb, right=rb, width=hl + hr, hl=hl, hr=hr,
                inter=bool(s.get("is_intersection", False)),
                poly=np.vstack([lb, rb[::-1]]),
                succ=[i for i in s["successors"]], pred=[i for i in s["predecessors"]],
                lnb=s.get("left_neighbor_id"), rnb=s.get("right_neighbor_id"),
            )

    def _heading_diff(self, sid, p, heading):
        c = self.segs[sid]["center"]
        k = int(np.argmin(np.linalg.norm(c - p, axis=1)))
        k = min(k, len(c) - 2)
        v = c[k + 1] - c[k]
        diff = np.arctan2(v[1], v[0]) - heading
        return abs((diff + np.pi) % (2 * np.pi) - np.pi)

    def candidates(self, p, heading):
        out = []
        for sid, s in self.segs.items():
            if _point_in_poly(p, s["poly"]) and self._heading_diff(sid, p, heading) < MAX_HEADING_DIFF:
                out.append(sid)
        return out

    def ego_segments(self, ego_xy, ego_h):
        seq, prev = [], None
        for p, h in zip(ego_xy, ego_h):
            cand = self.candidates(p, h)
            if not cand:
                seq.append(None)
                continue
            if prev in cand:
                cur = prev
            else:
                nxt = [c for c in cand if prev is not None and c in self.segs[prev]["succ"]]
                cur = nxt[0] if nxt else min(cand, key=lambda c: self._heading_diff(c, p, h))
            seq.append(cur)
            prev = cur
        return seq

    def corridor(self, sid, visited):
        def pick(opts):
            opts = [o for o in opts if o in self.segs]
            if not opts:
                return None
            hit = [o for o in opts if o in visited]
            return hit[0] if hit else opts[0]

        chain, L = [sid], 0.0
        cur = sid
        while L < BACK_M:
            nxt = pick(self.segs[cur]["pred"])
            if nxt is None or nxt in chain:
                break
            chain.insert(0, nxt)
            L += _seglen(self.segs[nxt]["center"])
            cur = nxt
        cur, L = sid, 0.0
        while L < AHEAD_M:
            nxt = pick(self.segs[cur]["succ"])
            if nxt is None or nxt in chain:
                break
            chain.append(nxt)
            L += _seglen(self.segs[nxt]["center"])
            cur = nxt
        pts, hl, hr, inter = [], [], [], []
        for i, c in enumerate(chain):
            s = self.segs[c]
            k = 0 if i == 0 else 1
            if k:
                hl[-1][-1] = min(hl[-1][-1], s["hl"][0])
                hr[-1][-1] = min(hr[-1][-1], s["hr"][0])
            pts.append(s["center"][k:])
            hl.append(s["hl"][k:].copy())
            hr.append(s["hr"][k:].copy())
            inter.append(np.full(len(s["center"]) - k, s["inter"]))
        return np.vstack(pts), np.concatenate(hl), np.concatenate(hr), np.concatenate(inter)


def project(points, line, hl, hr, inter=None):
    a, b = line[:-1], line[1:]
    ab = b - a
    L2 = np.sum(ab * ab, axis=1)
    L2[L2 == 0] = 1e-9
    seg_len = np.sqrt(L2)
    n = len(points)
    d = np.full(n, np.nan)
    w = np.full(n, np.nan)
    tang = np.full(n, np.nan)
    on_inter = np.zeros(n, bool)
    s_raw = np.full(n, np.nan)
    for i, p in enumerate(points):
        u = np.sum((p - a) * ab, axis=1) / L2
        uc = np.clip(u, 0, 1)
        proj = a + uc[:, None] * ab
        dist = np.linalg.norm(p - proj, axis=1)
        k = int(np.argmin(dist))
        if (k == 0 and u[k] < 0) or (k == len(a) - 1 and u[k] > 1):
            continue
        tv = ab[k] / seg_len[k]
        if uc[k] >= 1 and k + 1 < len(ab):
            tv = tv + ab[k + 1] / seg_len[k + 1]
        elif uc[k] <= 0 and k > 0:
            tv = tv + ab[k - 1] / seg_len[k - 1]
        v = p - proj[k]
        cross = tv[0] * v[1] - tv[1] * v[0]
        l_k = hl[k] + (hl[k + 1] - hl[k]) * uc[k]
        r_k = hr[k] + (hr[k + 1] - hr[k]) * uc[k]
        s_raw[i] = np.sign(cross) * dist[k]
        d[i] = s_raw[i] - (l_k - r_k) / 2
        w[i] = l_k + r_k
        tang[i] = np.arctan2(ab[k, 1], ab[k, 0])
        if inter is not None:
            on_inter[i] = bool(inter[k + 1])
    return d, w, tang, on_inter, s_raw
'''

_MOCK_BASELINE_PY = r'''"""Offline sehyun_1130 compatible rule baseline."""
import csv
import sys
from collections import defaultdict

from common import InputError, check_columns, parse_float, parse_frame, parse_id, read_csv

TRACK_COLS = ["seq_id", "track_id", "timestep", "x", "y"]

LANE_WIDTH = 3.5
MAX_AHEAD = 30.0
HORIZON_S = 2.5
MIN_V_LAT = 0.2
VEL_WINDOW = 5
HZ = 10.0
EPS = 1e-9


def approach_speed(y_prev, y_now, dt):
    side = 1.0 if y_now > 0 else -1.0
    return side * (y_prev - y_now) / dt


def judge(x, y, v_lat, w=LANE_WIDTH):
    in_adjacent = (w / 2) < abs(y) < 1.5 * w
    ahead = 0.0 <= x <= MAX_AHEAD
    if not (in_adjacent and ahead) or v_lat is None or v_lat < MIN_V_LAT - EPS:
        return 0, None
    time_to_boundary = (abs(y) - w / 2) / v_lat
    alarm = 1 if time_to_boundary <= HORIZON_S + EPS else 0
    return alarm, time_to_boundary


def run(rows):
    check_columns(rows, TRACK_COLS, "track_rows")
    tracks = defaultdict(dict)
    for i, r in enumerate(rows, start=2):
        where = f"track_rows row {i}"
        key = (parse_id(r["seq_id"], where, "seq_id"), parse_id(r["track_id"], where, "track_id"))
        t = parse_frame(r["timestep"], where, "timestep")
        if t in tracks[key]:
            raise InputError(f"{where}: duplicate (seq_id={key[0]}, track_id={key[1]}, timestep={t})")
        tracks[key][t] = (parse_float(r["x"], where, "x"), parse_float(r["y"], where, "y"))

    out = []
    for (seq_id, track_id), by_t in tracks.items():
        for t in sorted(by_t):
            x, y = by_t[t]
            prev = by_t.get(t - VEL_WINDOW)
            v_lat = None if prev is None else approach_speed(prev[1], y, VEL_WINDOW / HZ)
            alarm, score = judge(x, y, v_lat)
            out.append({
                "seq_id": seq_id,
                "track_id": track_id,
                "timestep": t,
                "alarm": alarm,
                "score": "" if score is None else round(score, 3),
            })
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(1)
    src, dst = sys.argv[1], sys.argv[2]
    try:
        out = run(read_csv(src, TRACK_COLS, "track_rows"))
    except InputError as e:
        print(f"InputError: {e}")
        sys.exit(2)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["seq_id", "track_id", "timestep", "alarm", "score"])
        wr.writeheader()
        wr.writerows(out)


if __name__ == "__main__":
    main()
'''

_MOCK_METRICS_PY = r'''"""Offline sehyun_1130 compatible evaluator and CLI."""
import csv
import json
import os
import sys
from collections import defaultdict

from common import (InputError, check_columns, normalize_id, parse_alarm, parse_frame,  # noqa: F401
                    parse_id, read_csv)

HZ = 10.0
WINDOW = 25

PRED_COLS = {
    "seq_id": "seq_id",
    "track_id": "track_id",
    "timestep": "timestep",
    "alarm": "alarm",
}

LABEL_COLS = ["seq_id", "track_id", "event_type", "t_start_idx", "t_cross_idx"]
EXCLUDE_COLS = ["seq_id", "track_id", "reason"]
HARDNEG_COLS = ["seq_id", "track_id", "t_cross_idx", "reason"]
EVENT_TYPES = {"cut_in", "cut_in_ambiguous", "hard_decel"}


def load_labels(rows):
    rows = list(rows)
    check_columns(rows, LABEL_COLS, "label_rows")
    events = defaultdict(list)
    excluded = set()
    seen = set()
    for i, r in enumerate(rows, start=2):
        where = f"label_rows row {i}"
        key = (parse_id(r["seq_id"], where, "seq_id"), parse_id(r["track_id"], where, "track_id"))
        et = r["event_type"].strip()
        if et not in EVENT_TYPES:
            raise InputError(f"{where}: unknown event_type ({et!r})")
        if et == "cut_in":
            t_start = parse_frame(r["t_start_idx"], where, "t_start_idx")
            t_cross = parse_frame(r["t_cross_idx"], where, "t_cross_idx")
            if t_start != t_cross - WINDOW or t_start < 0:
                raise InputError(
                    f"{where}: t_start_idx must equal t_cross_idx - {WINDOW} and >= 0 "
                    f"(t_start_idx={t_start}, t_cross_idx={t_cross})"
                )
            if (key, t_cross) in seen:
                raise InputError(f"{where}: duplicate cut_in label ({key}, {t_cross})")
            seen.add((key, t_cross))
            events[key].append({"t_start": t_start, "t_cross": t_cross})
        elif et == "cut_in_ambiguous":
            excluded.add(key)
    return events, excluded


def load_predictions(rows):
    c = PRED_COLS
    req = list(c.values())
    rows = list(rows)
    check_columns(rows, req, "pred_rows")
    preds = defaultdict(dict)
    for i, r in enumerate(rows, start=2):
        where = f"pred_rows row {i}"
        key = (parse_id(r[c["seq_id"]], where, "seq_id"), parse_id(r[c["track_id"]], where, "track_id"))
        t = parse_frame(r[c["timestep"]], where, "timestep")
        if t in preds[key]:
            raise InputError(f"{where}: duplicate prediction ({key}, {t})")
        preds[key][t] = parse_alarm(r[c["alarm"]], where)
    return preds


def load_exclusions(rows):
    rows = list(rows)
    check_columns(rows, EXCLUDE_COLS, "exclude_rows")
    out = {}
    for i, r in enumerate(rows, start=2):
        where = f"exclude_rows row {i}"
        key = (parse_id(r["seq_id"], where, "seq_id"), parse_id(r["track_id"], where, "track_id"))
        out.setdefault(key, (r["reason"] or "").strip() or "unspecified")
    return out


def load_hard_negatives(rows):
    rows = list(rows)
    check_columns(rows, HARDNEG_COLS, "hardneg_rows")
    out = defaultdict(list)
    for i, r in enumerate(rows, start=2):
        where = f"hardneg_rows row {i}"
        key = (parse_id(r["seq_id"], where, "seq_id"), parse_id(r["track_id"], where, "track_id"))
        t = parse_frame(r["t_cross_idx"], where, "t_cross_idx")
        out[key].append((t - WINDOW, t, (r["reason"] or "").strip() or "unspecified"))
    return out


def alarm_episodes(frames):
    eps = []
    start = prev = None
    for t in sorted(frames):
        if frames[t] == 1:
            if start is not None and t == prev + 1:
                prev = t
            else:
                if start is not None:
                    eps.append((start, prev))
                start = prev = t
    if start is not None:
        eps.append((start, prev))
    return eps


def safe_div(a, b):
    return a / b if b else None


def evaluate(label_rows, pred_rows, exclude_rows=None, hardneg_rows=None):
    events, ambiguous = load_labels(label_rows)
    preds = load_predictions(pred_rows)
    extra = load_exclusions(exclude_rows) if exclude_rows else {}
    excluded = ambiguous | set(extra)
    n_excluded_events = sum(len(evs) for k, evs in events.items() if k in extra and k not in ambiguous)
    hard = load_hard_negatives(hardneg_rows) if hardneg_rows else {}
    n_hard_fp = 0
    hard_fp_by_reason = defaultdict(int)
    reasons = defaultdict(int)
    for k, why in extra.items():
        if k not in ambiguous:
            reasons[why] += 1

    tp = fp = fn = tn = 0
    n_ep = n_ep_true = 0
    event_rows = []

    for key, frames in preds.items():
        if key in excluded:
            continue
        evs = events.get(key, [])

        def in_window(t):
            return any(e["t_start"] <= t <= e["t_cross"] for e in evs)

        for t, a in frames.items():
            gt = in_window(t)
            if a and gt:
                tp += 1
            elif a and not gt:
                fp += 1
            elif not a and gt:
                fn += 1
            else:
                tn += 1

        for s, e in alarm_episodes(frames):
            n_ep += 1
            if any(s <= ev["t_cross"] and e >= ev["t_start"] for ev in evs):
                n_ep_true += 1
            else:
                hit = [why for hs, he, why in hard.get(key, []) if s <= he and e >= hs]
                if hit:
                    n_hard_fp += 1
                    hard_fp_by_reason[sorted(hit)[0]] += 1

        for ev in evs:
            hits = [t for t, a in frames.items() if a and ev["t_start"] <= t <= ev["t_cross"]]
            first = min(hits) if hits else None
            event_rows.append({
                "seq_id": key[0],
                "track_id": key[1],
                "t_start_idx": ev["t_start"],
                "t_cross_idx": ev["t_cross"],
                "detected": 1 if hits else 0,
                "first_alarm_idx": "" if first is None else first,
                "lead_time_s": "" if first is None else round((ev["t_cross"] - first) / HZ, 2),
            })

    for key, evs in events.items():
        if key in preds or key in excluded:
            continue
        for ev in evs:
            event_rows.append({
                "seq_id": key[0],
                "track_id": key[1],
                "t_start_idx": ev["t_start"],
                "t_cross_idx": ev["t_cross"],
                "detected": 0,
                "first_alarm_idx": "",
                "lead_time_s": "",
            })

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)

    n_events = len(event_rows)
    n_detected = sum(r["detected"] for r in event_rows)
    leads = sorted(r["lead_time_s"] for r in event_rows if r["detected"])
    ev_precision = safe_div(n_ep_true, n_ep)
    ev_recall = safe_div(n_detected, n_events)

    summary = {
        "frame": {
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision, "recall": recall, "f1": f1,
        },
        "event": {
            "n_cut_in_events": n_events,
            "n_detected": n_detected,
            "recall": ev_recall,
            "n_alarm_episodes": n_ep,
            "n_true_alarm_episodes": n_ep_true,
            "n_false_alarm_episodes": n_ep - n_ep_true,
            "precision": ev_precision,
        },
        "lead_time_s": {
            "mean": safe_div(sum(leads), len(leads)),
            "median": (leads[len(leads) // 2] if len(leads) % 2
                       else (leads[len(leads) // 2 - 1] + leads[len(leads) // 2]) / 2) if leads else None,
            "min": leads[0] if leads else None,
            "max": leads[-1] if leads else None,
        },
        "n_excluded_ambiguous_tracks": len(ambiguous),
        "hard_negatives": {
            "listed_tracks": len(hard),
            "n_false_alarm_episodes_on_hard_negatives": n_hard_fp,
            "by_reason": dict(sorted(hard_fp_by_reason.items())),
            "share_of_false_alarms": safe_div(n_hard_fp, n_ep - n_ep_true),
        } if hard else None,
        "excluded_by_list": {
            "n_tracks": len(set(extra) - ambiguous),
            "n_cut_in_events": n_excluded_events,
            "tracks_by_reason": dict(sorted(reasons.items())),
        },
    }
    return summary, event_rows


def fmt(v):
    return "-" if v is None else f"{v:.3f}"


def main():
    args, exclude_paths, hardneg_path = [], [], None
    it = iter(sys.argv[1:])
    for a in it:
        if a in ("--exclude", "--hard-negatives"):
            p = next(it, None)
            if p is None:
                print(f"{a} requires a path")
                sys.exit(1)
            if a == "--exclude":
                exclude_paths.append(p)
            else:
                hardneg_path = p
        else:
            args.append(a)
    if len(args) not in (2, 3):
        sys.exit(1)
    label_path, pred_path = args[0], args[1]
    out_dir = args[2] if len(args) == 3 else None

    try:
        exclude_rows = []
        for p in exclude_paths:
            exclude_rows += read_csv(p, EXCLUDE_COLS, "exclude_rows")
        summary, event_rows = evaluate(
            read_csv(label_path, LABEL_COLS, "label_rows"),
            read_csv(pred_path, list(PRED_COLS.values()), "pred_rows"),
            exclude_rows or None,
            read_csv(hardneg_path, HARDNEG_COLS, "hardneg_rows") if hardneg_path else None,
        )
    except InputError as e:
        print(f"InputError: {e}")
        sys.exit(2)

    f, e, l = summary["frame"], summary["event"], summary["lead_time_s"]
    print("[frame] precision=%s recall=%s f1=%s (TP=%d, FP=%d, FN=%d, TN=%d)"
          % (fmt(f["precision"]), fmt(f["recall"]), fmt(f["f1"]), f["TP"], f["FP"], f["FN"], f["TN"]))
    print("[event] precision=%s recall=%s (caught=%d/%d, false_alarms=%d)"
          % (fmt(e["precision"]), fmt(e["recall"]), e["n_detected"], e["n_cut_in_events"],
             e["n_false_alarm_episodes"]))
    print("[lead_time_s] mean=%s median=%s (min=%s, max=%s)"
          % (fmt(l["mean"]), fmt(l["median"]), fmt(l["min"]), fmt(l["max"])))

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, "events.csv"), "w", newline="", encoding="utf-8") as fp:
            wr = csv.DictWriter(fp, fieldnames=["seq_id", "track_id", "t_start_idx", "t_cross_idx",
                                                "detected", "first_alarm_idx", "lead_time_s"])
            wr.writeheader()
            wr.writerows(event_rows)


if __name__ == "__main__":
    main()
'''
