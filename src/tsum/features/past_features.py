"""Past-trajectory feature extractor (26 features) with strict causality and gap resilience."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tsum.features.curvature import (
    estimate_ego_kinematics,
    estimate_ego_kinematics_shard,
    to_curved_lateral,
)
from tsum.models.m4_rule import normalize_id
from tsum.schema import (
    HZ,
    KEY_COLS,
    LANE_WIDTH,
    OBS_STEPS,
    PAST_FEATURE_COLS,
    bev_obs_mask,
    roi_mask,
)

_BATCH_SIZE: int = 200_000
_REVERSAL_EPS_MPS: float = 0.05
_APPROACH_EPS_M: float = 1e-4
_MIN_TTC_SPEED_MPS: float = 0.05


def _batch_ols_slope(vals: np.ndarray, mask: np.ndarray, t_sec: np.ndarray) -> np.ndarray:
    """Vectorized ordinary least-squares slope along axis=1, guarding `< 2` valid steps."""
    cnt = mask.sum(axis=1, keepdims=True)
    safe_cnt = np.maximum(cnt, 1)
    t_b = np.broadcast_to(t_sec, vals.shape)
    t_mean = np.where(mask, t_b, 0.0).sum(axis=1, keepdims=True) / safe_cnt
    dt = np.where(mask, t_b - t_mean, 0.0)
    denom = (dt * dt).sum(axis=1)
    v_clean = np.where(mask, vals, 0.0)
    v_mean = v_clean.sum(axis=1, keepdims=True) / safe_cnt
    num = (dt * (v_clean - v_mean)).sum(axis=1)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    return np.where((cnt[:, 0] >= 2) & (denom > 0.0), num / safe_denom, 0.0)


def _batch_approach_frac(abs_yc: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fraction of consecutive valid step pairs moving closer to ego lane centerline."""
    b, w = abs_yc.shape
    if w < 2:
        return np.zeros(b, dtype=np.float64)
    grid = np.broadcast_to(np.arange(w), (b, w))
    last_before = np.maximum.accumulate(np.where(mask, grid, -1), axis=1)
    prev_idx = np.full((b, w), -1, dtype=np.int64)
    prev_idx[:, 1:] = last_before[:, :-1]
    pair_ok = mask & (prev_idx >= 0)
    prev_val = np.take_along_axis(abs_yc, np.maximum(prev_idx, 0), axis=1)
    n_pairs = pair_ok.sum(axis=1)
    approaching = pair_ok & (abs_yc < (prev_val - _APPROACH_EPS_M))
    return np.where(n_pairs > 0, approaching.sum(axis=1) / np.maximum(n_pairs, 1), 0.0)


def _extract_past_batch(
    obs_xy: np.ndarray,
    obs_valid: np.ndarray,
    v_ego: np.ndarray,
    omega_ego: np.ndarray,
    kappa_ego: np.ndarray,
) -> np.ndarray:
    """Compute `(B, 26)` finite float64 array matching `PAST_FEATURE_COLS`."""
    xy = np.asarray(obs_xy, dtype=np.float64)
    valid = np.asarray(obs_valid, dtype=bool) & np.isfinite(xy).all(axis=-1)
    b, w, _ = xy.shape

    x = np.where(valid, xy[..., 0], 0.0)
    y = np.where(valid, xy[..., 1], 0.0)
    y_curv = np.where(valid, to_curved_lateral(x, y, kappa_ego[:, None]), 0.0)
    abs_y = np.abs(y)
    abs_yc = np.abs(y_curv)

    grid = np.broadcast_to(np.arange(w), (b, w))
    last_idx = np.where(valid, grid, -1).max(axis=1)
    has_any = last_idx >= 0
    safe_last = np.maximum(last_idx, 0)[:, None]

    x_tc = np.where(has_any, np.take_along_axis(x, safe_last, axis=1)[:, 0], 0.0)
    y_tc = np.where(has_any, np.take_along_axis(y, safe_last, axis=1)[:, 0], 0.0)
    abs_y_tc = np.abs(y_tc)
    y_curv_tc = np.where(has_any, np.take_along_axis(y_curv, safe_last, axis=1)[:, 0], 0.0)
    abs_y_curv_tc = np.abs(y_curv_tc)
    dist_to_bound_curv = abs_y_curv_tc - (LANE_WIDTH / 2.0)

    t_sec = np.arange(w, dtype=np.float64) / HZ
    v_lat_app_05 = -_batch_ols_slope(abs_y[:, -5:], valid[:, -5:], t_sec[-5:])
    v_lat_app_10 = -_batch_ols_slope(abs_y[:, -10:], valid[:, -10:], t_sec[-10:])
    v_lat_app_20 = -_batch_ols_slope(abs_y, valid, t_sec)

    v_lat_app_curv_05 = -_batch_ols_slope(abs_yc[:, -5:], valid[:, -5:], t_sec[-5:])
    v_lat_app_curv_10 = -_batch_ols_slope(abs_yc[:, -10:], valid[:, -10:], t_sec[-10:])
    v_lat_app_curv_20 = -_batch_ols_slope(abs_yc, valid, t_sec)

    vx_rel_10 = _batch_ols_slope(x[:, -10:], valid[:, -10:], t_sec[-10:])

    mid = w // 2
    both_halves = (valid[:, :mid].sum(axis=1) >= 2) & (valid[:, mid:].sum(axis=1) >= 2)
    vx_1 = _batch_ols_slope(x[:, :mid], valid[:, :mid], t_sec[:mid])
    vx_2 = _batch_ols_slope(x[:, mid:], valid[:, mid:], t_sec[mid:])
    ax_rel_20 = np.where(both_halves, vx_2 - vx_1, 0.0)

    vy_1 = -_batch_ols_slope(abs_yc[:, :mid], valid[:, :mid], t_sec[:mid])
    vy_2 = -_batch_ols_slope(abs_yc[:, mid:], valid[:, mid:], t_sec[mid:])
    ay_lat_curv_20 = np.where(both_halves, vy_2 - vy_1, 0.0)

    approach_frac_10 = _batch_approach_frac(abs_yc[:, -10:], valid[:, -10:])
    approach_frac_20 = _batch_approach_frac(abs_yc, valid)

    min_abs_yc = np.where(valid, abs_yc, np.inf).min(axis=1)
    min_abs_yc = np.where(np.isfinite(min_abs_yc), min_abs_yc, abs_y_curv_tc)
    rebound_delta = np.maximum(abs_y_curv_tc - min_abs_yc, 0.0)

    # Lateral velocity sign reversal (approaching <-> retreating) across valid consecutive pairs
    last_before = np.maximum.accumulate(np.where(valid, grid, -1), axis=1)
    prev_idx = np.full((b, w), -1, dtype=np.int64)
    prev_idx[:, 1:] = last_before[:, :-1]
    pair_ok = valid & (prev_idx >= 0)
    safe_prev = np.maximum(prev_idx, 0)
    prev_abs_yc = np.take_along_axis(abs_yc, safe_prev, axis=1)
    dt_steps = np.where(pair_ok, grid - safe_prev, 1)
    dv = np.where(pair_ok, -(abs_yc - prev_abs_yc) / (dt_steps / HZ), 0.0)
    sign = np.where(
        pair_ok & (dv > _REVERSAL_EPS_MPS),
        1,
        np.where(pair_ok & (dv < -_REVERSAL_EPS_MPS), -1, 0),
    )
    nz = sign != 0
    last_nz_idx = np.maximum.accumulate(np.where(nz, grid, -1), axis=1)
    prev_nz_idx = np.full((b, w), -1, dtype=np.int64)
    prev_nz_idx[:, 1:] = last_nz_idx[:, :-1]
    has_prev_nz = nz & (prev_nz_idx >= 0)
    prev_nz_sign = np.take_along_axis(sign, np.maximum(prev_nz_idx, 0), axis=1)
    flipped = has_prev_nz & (sign != prev_nz_sign)
    lat_sign_reversed = flipped.any(axis=1).astype(np.float64)
    last_flip_step = np.where(flipped, grid, -1).max(axis=1)
    steps_since_reversal = np.where(
        lat_sign_reversed > 0.0,
        ((w - 1) - last_flip_step).astype(np.float64),
        float(OBS_STEPS),
    )

    ttc_curv = np.maximum(abs_y_curv_tc - (LANE_WIDTH / 2.0), 0.0) / np.maximum(
        v_lat_app_curv_10, _MIN_TTC_SPEED_MPS
    )

    obs_valid_count = valid.sum(axis=1).astype(np.float64)
    recent_gap_05 = (~valid[:, -5:]).sum(axis=1).astype(np.float64)

    cols = [
        x_tc, y_tc, abs_y_tc, y_curv_tc, abs_y_curv_tc, dist_to_bound_curv,
        v_lat_app_05, v_lat_app_10, v_lat_app_20,
        v_lat_app_curv_05, v_lat_app_curv_10, v_lat_app_curv_20,
        vx_rel_10, ax_rel_20, ay_lat_curv_20,
        approach_frac_10, approach_frac_20, rebound_delta,
        lat_sign_reversed, steps_since_reversal, ttc_curv,
        v_ego, omega_ego, kappa_ego, obs_valid_count, recent_gap_05,
    ]
    out = np.column_stack(cols)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_past_window_features(
    obs_xy: np.ndarray,
    obs_valid: np.ndarray,
    ego_pose: np.ndarray,
    tc: int,
) -> dict[str, float]:
    """Extract the 26 `PAST_FEATURE_COLS` for one `(OBS_STEPS, 2)` past window at `tc`."""
    v_ego, omega_ego, kappa_ego = estimate_ego_kinematics(ego_pose, tc)
    arr = _extract_past_batch(
        np.asarray(obs_xy, dtype=np.float64)[None],
        np.asarray(obs_valid, dtype=bool)[None],
        np.array([v_ego], dtype=np.float64),
        np.array([omega_ego], dtype=np.float64),
        np.array([kappa_ego], dtype=np.float64),
    )[0]
    return {
        col: float(val) if math.isfinite(float(val)) else 0.0
        for col, val in zip(PAST_FEATURE_COLS, arr)
    }


def build_past_feature_table(
    shard_path: Path,
    index_rows: np.ndarray,
    out_parquet: Path,
    *,
    roi_cfg: dict[str, Any] | None = None,
) -> Path:
    """Filter `(row, tc, slot)` windows by ROI and write 26 past features to Parquet."""
    shard_dir = Path(shard_path)
    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    idx = np.asarray(index_rows, dtype=np.int64)
    if idx.ndim != 2 or idx.shape[1] != 3:
        raise ValueError(f"index_rows must have shape (N, 3) of (row, tc, slot), got {idx.shape}")
    if len(idx) > 0 and int(idx[:, 1].min()) < OBS_STEPS - 1:
        raise ValueError(f"index_rows tc must be >= {OBS_STEPS - 1}, got min={int(idx[:, 1].min())}")

    rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
    ego_pose = np.load(shard_dir / "ego_pose.npy", mmap_mode="r")
    seq_df = pd.read_parquet(shard_dir / "seq_ids.parquet")
    trk_df = pd.read_parquet(shard_dir / "track_ids.parquet")
    n_seq, n_slots, _, _ = rel_xy.shape

    if len(idx) == 0:
        keep_idx = idx
    else:
        r_all, tc_all, s_all = idx[:, 0], idx[:, 1], idx[:, 2]
        in_roi = roi_mask(
            rel_xy[r_all, s_all, tc_all, 0],
            rel_xy[r_all, s_all, tc_all, 1],
            valid[r_all, s_all, tc_all],
            **(roi_cfg or {}),
        )
        keep_idx = idx[in_roi]

    n_keep = len(keep_idx)
    if n_keep == 0:
        empty_data: dict[str, Any] = {
            "seq_id": pd.Series([], dtype="string"),
            "track_id": pd.Series([], dtype="string"),
            "timestep": pd.Series([], dtype="int64"),
        }
        for col in PAST_FEATURE_COLS:
            empty_data[col] = pd.Series([], dtype="float32")
        pd.DataFrame(empty_data).to_parquet(out_path, index=False)
        return out_path

    r_kept, tc_kept, s_kept = keep_idx[:, 0], keep_idx[:, 1], keep_idx[:, 2]
    t0_kept = tc_kept - (OBS_STEPS - 1)

    seq_lookup = np.empty(n_seq, dtype=object)
    seq_lookup[seq_df["row"].to_numpy(np.int64)] = [normalize_id(s) for s in seq_df["seq_id"]]
    tid_lookup = np.empty((n_seq, n_slots), dtype=object)
    tid_lookup[trk_df["row"].to_numpy(np.int64), trk_df["slot"].to_numpy(np.int64)] = [
        normalize_id(t) for t in trk_df["track_id"]
    ]

    v_shard, w_shard, k_shard = estimate_ego_kinematics_shard(ego_pose)
    feats = np.empty((n_keep, len(PAST_FEATURE_COLS)), dtype=np.float32)

    for lo in range(0, n_keep, _BATCH_SIZE):
        hi = min(n_keep, lo + _BATCH_SIZE)
        steps = t0_kept[lo:hi, None] + np.arange(OBS_STEPS)
        rr = r_kept[lo:hi, None]
        ss = s_kept[lo:hi, None]
        xy_win = np.asarray(rel_xy[rr, ss, steps], dtype=np.float64)
        val_win = bev_obs_mask(xy_win, np.asarray(valid[rr, ss, steps], dtype=bool))
        batch_feats = _extract_past_batch(
            xy_win,
            val_win,
            v_shard[r_kept[lo:hi], tc_kept[lo:hi]],
            w_shard[r_kept[lo:hi], tc_kept[lo:hi]],
            k_shard[r_kept[lo:hi], tc_kept[lo:hi]],
        )
        feats[lo:hi] = batch_feats.astype(np.float32)

    df_dict: dict[str, Any] = {
        "seq_id": pd.Series(seq_lookup[r_kept], dtype="string"),
        "track_id": pd.Series(tid_lookup[r_kept, s_kept], dtype="string"),
        "timestep": tc_kept.astype(np.int64),
    }
    for j, col in enumerate(PAST_FEATURE_COLS):
        df_dict[col] = feats[:, j]

    out_df = pd.DataFrame(df_dict, columns=[*KEY_COLS, *PAST_FEATURE_COLS])
    out_df.to_parquet(out_path, index=False)
    return out_path
