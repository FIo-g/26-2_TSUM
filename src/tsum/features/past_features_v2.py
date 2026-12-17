"""Map-free causal v2 past features (+17 cols: world speed, neighbor flow, multi-scale curvature)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tsum.features.curvature import estimate_ego_kinematics_shard, to_curved_lateral
from tsum.features.past_features import build_past_feature_table
from tsum.models.m4_rule import normalize_id
from tsum.schema import (
    HZ,
    KEY_COLS,
    OBS_STEPS,
    PAST_FEATURE_COLS,
    PAST_V2_EXTRA_COLS,
    PAST_V2_FEATURE_COLS,
    bev_obs_mask,
    roi_mask,
)

_SEQ_CHUNK: int = 512
_MOVING_NBR_SPEED_MPS: float = 1.5
_MIN_HEADING_SPEED_MPS: float = 1.0


def _ols_slope_last_axis(vals: np.ndarray, mask: np.ndarray, t_sec: np.ndarray) -> np.ndarray:
    """Vectorized OLS slope along last axis of `vals (..., W)`, guarding `< 2` valid steps."""
    cnt = mask.sum(axis=-1, keepdims=True)
    safe_cnt = np.maximum(cnt, 1)
    t_b = np.broadcast_to(t_sec, vals.shape)
    t_mean = np.where(mask, t_b, 0.0).sum(axis=-1, keepdims=True) / safe_cnt
    dt = np.where(mask, t_b - t_mean, 0.0)
    denom = (dt * dt).sum(axis=-1)
    v_clean = np.where(mask, vals, 0.0)
    v_mean = v_clean.sum(axis=-1, keepdims=True) / safe_cnt
    num = (dt * (v_clean - v_mean)).sum(axis=-1)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    return np.where((cnt[..., 0] >= 2) & (denom > 0.0), num / safe_denom, 0.0)


def _world_path_speed_and_disp(
    wx_win: np.ndarray,
    wy_win: np.ndarray,
    mask_win: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame path speed (m/s) and net displacement (m) over `(..., W)` causal window."""
    w = wx_win.shape[-1]
    if w < 2:
        zeros = np.zeros(wx_win.shape[:-1], dtype=np.float64)
        return zeros, zeros

    grid = np.broadcast_to(np.arange(w, dtype=np.int64), wx_win.shape)
    first_idx = np.where(mask_win, grid, w).min(axis=-1)
    last_idx = np.where(mask_win, grid, -1).max(axis=-1)
    has_pair = (mask_win.sum(axis=-1) >= 2) & (last_idx > first_idx)
    safe_first = np.where(has_pair, first_idx, 0)[..., None]
    safe_last = np.where(has_pair, last_idx, 0)[..., None]

    wx_first = np.take_along_axis(wx_win, safe_first, axis=-1)[..., 0]
    wy_first = np.take_along_axis(wy_win, safe_first, axis=-1)[..., 0]
    wx_last = np.take_along_axis(wx_win, safe_last, axis=-1)[..., 0]
    wy_last = np.take_along_axis(wy_win, safe_last, axis=-1)[..., 0]
    net_disp = np.where(has_pair, np.hypot(wx_last - wx_first, wy_last - wy_first), 0.0)

    # Sum segment lengths across consecutive valid observations (robust to single-frame gaps)
    last_before = np.maximum.accumulate(np.where(mask_win, grid, -1), axis=-1)
    prev_idx = np.full(wx_win.shape, -1, dtype=np.int64)
    prev_idx[..., 1:] = last_before[..., :-1]
    pair_ok = mask_win & (prev_idx >= 0)
    safe_prev = np.maximum(prev_idx, 0)
    prev_wx = np.take_along_axis(wx_win, safe_prev, axis=-1)
    prev_wy = np.take_along_axis(wy_win, safe_prev, axis=-1)
    seg_len = np.where(pair_ok, np.hypot(wx_win - prev_wx, wy_win - prev_wy), 0.0)
    path_dist = seg_len.sum(axis=-1)

    dt = np.where(has_pair, (last_idx - first_idx) / HZ, 1.0)
    speed = np.where(has_pair, path_dist / dt, 0.0)
    return speed, net_disp


def _nanmedian_safe(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise median over `arr (M, A)` where `mask (M, A)` is True; returns 0.0 on empty rows."""
    m = arr.shape[0]
    out = np.zeros(m, dtype=np.float64)
    has_any = mask.any(axis=1)
    if not has_any.any():
        return out
    sub = np.where(mask[has_any], arr[has_any], np.nan)
    with np.errstate(all="ignore"):
        out[has_any] = np.nanmedian(sub, axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_past_v2_extra_shard(
    shard_path: Path,
    keep_idx: np.ndarray,
    *,
    seq_chunk: int = _SEQ_CHUNK,
) -> pd.DataFrame:
    """Extract the 17 strictly causal `PAST_V2_EXTRA_COLS` for `(row, tc, slot)` windows in a shard."""
    shard_dir = Path(shard_path)
    idx = np.asarray(keep_idx, dtype=np.int64)
    if idx.ndim != 2 or idx.shape[1] != 3:
        raise ValueError(f"keep_idx must have shape (N, 3) of (row, tc, slot), got {idx.shape}")
    n_keep = len(idx)
    if n_keep == 0:
        empty: dict[str, Any] = {
            "seq_id": pd.Series([], dtype="string"),
            "track_id": pd.Series([], dtype="string"),
            "timestep": pd.Series([], dtype="int64"),
        }
        for col in PAST_V2_EXTRA_COLS:
            empty[col] = pd.Series([], dtype="float32")
        return pd.DataFrame(empty, columns=[*KEY_COLS, *PAST_V2_EXTRA_COLS])
    if int(idx[:, 1].min()) < OBS_STEPS - 1:
        raise ValueError(f"keep_idx tc must be >= {OBS_STEPS - 1}, got min={int(idx[:, 1].min())}")

    rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(shard_dir / "agent_meta.npy", mmap_mode="r")
    ego_pose = np.load(shard_dir / "ego_pose.npy", mmap_mode="r")
    seq_df = pd.read_parquet(shard_dir / "seq_ids.parquet")
    trk_df = pd.read_parquet(shard_dir / "track_ids.parquet")
    n_seq, n_slots, _, _ = rel_xy.shape

    seq_lookup = np.empty(n_seq, dtype=object)
    seq_lookup[seq_df["row"].to_numpy(np.int64)] = [normalize_id(s) for s in seq_df["seq_id"]]
    tid_lookup = np.empty((n_seq, n_slots), dtype=object)
    tid_lookup[trk_df["row"].to_numpy(np.int64), trk_df["slot"].to_numpy(np.int64)] = [
        normalize_id(t) for t in trk_df["track_id"]
    ]

    r_all, tc_all, s_all = idx[:, 0], idx[:, 1], idx[:, 2]
    out_arr = np.zeros((n_keep, len(PAST_V2_EXTRA_COLS)), dtype=np.float32)

    t_sec_10 = np.arange(10, dtype=np.float64) / HZ
    slot_grid = np.arange(n_slots, dtype=np.int64)[None, :]

    for s0 in range(0, n_seq, max(int(seq_chunk), 1)):
        s1 = min(n_seq, s0 + max(int(seq_chunk), 1))
        in_chunk = np.flatnonzero((r_all >= s0) & (r_all < s1))
        if in_chunk.size == 0:
            continue

        rel_c = np.asarray(rel_xy[s0:s1], dtype=np.float64)
        val_c = np.asarray(valid[s0:s1], dtype=bool)
        meta_c = np.asarray(agent_meta[s0:s1])
        pose_c = np.asarray(ego_pose[s0:s1], dtype=np.float64)

        veh_actor = np.isin(meta_c[..., 0], (0, 4)) & (meta_c[..., 1] != 0)
        bev_ok = bev_obs_mask(rel_c, val_c) & veh_actor[:, :, None]

        ex = pose_c[:, None, :, 0]
        ey = pose_c[:, None, :, 1]
        eh = pose_c[:, None, :, 2]
        cos_h = np.cos(eh)
        sin_h = np.sin(eh)
        rx = np.where(bev_ok, rel_c[..., 0], 0.0)
        ry = np.where(bev_ok, rel_c[..., 1], 0.0)
        wx = ex + cos_h * rx - sin_h * ry
        wy = ey + sin_h * rx + cos_h * ry

        v_ego_10, _, k_10 = estimate_ego_kinematics_shard(pose_c, window_steps=10)
        _, _, k_05 = estimate_ego_kinematics_shard(pose_c, window_steps=5)
        _, _, k_20 = estimate_ego_kinematics_shard(pose_c, window_steps=20)

        r_loc = r_all[in_chunk] - s0
        tc_loc = tc_all[in_chunk]
        s_loc = s_all[in_chunk]

        for tc in np.unique(tc_loc):
            tc_i = int(tc)
            pos = np.flatnonzero(tc_loc == tc_i)
            g_pos = in_chunk[pos]
            rr = r_loc[pos]
            ss = s_loc[pos]

            lo05 = max(0, tc_i - 4)
            lo10 = max(0, tc_i - 9)
            lo20 = max(0, tc_i - 19)
            hi = tc_i + 1

            v_abs_05_all, _ = _world_path_speed_and_disp(
                wx[:, :, lo05:hi], wy[:, :, lo05:hi], bev_ok[:, :, lo05:hi]
            )
            v_abs_10_all, disp_10_all = _world_path_speed_and_disp(
                wx[:, :, lo10:hi], wy[:, :, lo10:hi], bev_ok[:, :, lo10:hi]
            )
            v_abs_20_all, _ = _world_path_speed_and_disp(
                wx[:, :, lo20:hi], wy[:, :, lo20:hi], bev_ok[:, :, lo20:hi]
            )

            w10_len = hi - lo10
            t10 = t_sec_10[:w10_len]
            m10 = bev_ok[:, :, lo10:hi]
            vx_w_10 = _ols_slope_last_axis(wx[:, :, lo10:hi], m10, t10)
            vy_w_10 = _ols_slope_last_axis(wy[:, :, lo10:hi], m10, t10)
            spd_ols_10 = np.hypot(vx_w_10, vy_w_10)
            h_ego_tc = pose_c[:, tc_i, 2][:, None]
            raw_dpsi = np.arctan2(vy_w_10, vx_w_10) - h_ego_tc
            d_psi_all = np.where(
                (v_abs_10_all >= _MIN_HEADING_SPEED_MPS) & (spd_ols_10 >= _MIN_HEADING_SPEED_MPS),
                np.arctan2(np.sin(raw_dpsi), np.cos(raw_dpsi)),
                0.0,
            )

            vy_10_all = _ols_slope_last_axis(ry[:, :, lo10:hi], m10, t10)
            y_curv_10 = to_curved_lateral(rx[:, :, lo10:hi], ry[:, :, lo10:hi], k_10[:, tc_i][:, None, None])
            vy_curv_10_all = _ols_slope_last_axis(y_curv_10, m10, t10)

            moving_all = bev_ok[:, :, tc_i] & (v_abs_10_all >= _MOVING_NBR_SPEED_MPS)
            y_tc_all = ry[:, :, tc_i]

            # Self kinematics
            v05_s = v_abs_05_all[rr, ss]
            v10_s = v_abs_10_all[rr, ss]
            v20_s = v_abs_20_all[rr, ss]
            disp10_s = disp_10_all[rr, ss]
            vego_s = v_ego_10[rr, tc_i]
            v_ratio_s = np.clip(v10_s / np.maximum(vego_s, 1.0), 0.0, 5.0)
            y_self = y_tc_all[rr, ss]
            sign_y = np.where(y_self >= 0.0, 1.0, -1.0)
            dpsi_s = d_psi_all[rr, ss]
            heading_toward = np.where(v10_s >= _MIN_HEADING_SPEED_MPS, -sign_y * np.sin(dpsi_s), 0.0)

            # Exact leave-one-out neighbor flow
            nbr_mask = moving_all[rr] & (slot_grid != ss[:, None])
            nbr_cnt = nbr_mask.sum(axis=1).astype(np.float64)
            nbr_same_side = (nbr_mask & ((y_tc_all[rr] * y_self[:, None]) > 0.0)).sum(axis=1).astype(np.float64)

            nbr_med_vy = _nanmedian_safe(vy_10_all[rr], nbr_mask)
            nbr_med_vy_c = _nanmedian_safe(vy_curv_10_all[rr], nbr_mask)
            target_vs_nbr_vy = sign_y * (nbr_med_vy - vy_10_all[rr, ss])
            target_vs_nbr_vy_c = sign_y * (nbr_med_vy_c - vy_curv_10_all[rr, ss])

            nbr_sin = _nanmedian_safe(np.sin(d_psi_all[rr]), nbr_mask)
            nbr_cos = _nanmedian_safe(np.cos(d_psi_all[rr]), nbr_mask)
            nbr_med_h = np.where(nbr_cnt > 0.0, np.arctan2(nbr_sin, nbr_cos), 0.0)
            h_diff = dpsi_s - nbr_med_h
            h_diff = np.arctan2(np.sin(h_diff), np.cos(h_diff))
            target_vs_nbr_h = np.where(v10_s >= _MIN_HEADING_SPEED_MPS, -sign_y * h_diff, 0.0)

            k05_s = k_05[rr, tc_i]
            k20_s = k_20[rr, tc_i]
            dk_s = k05_s - k20_s

            block = np.column_stack([
                v05_s, v10_s, v20_s, disp10_s, v_ratio_s, heading_toward,
                nbr_cnt, nbr_same_side, nbr_med_vy, nbr_med_vy_c,
                target_vs_nbr_vy, target_vs_nbr_vy_c, nbr_med_h, target_vs_nbr_h,
                k05_s, k20_s, dk_s,
            ])
            out_arr[g_pos] = np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    df_dict: dict[str, Any] = {
        "seq_id": pd.Series(seq_lookup[r_all], dtype="string"),
        "track_id": pd.Series(tid_lookup[r_all, s_all], dtype="string"),
        "timestep": tc_all.astype(np.int64),
    }
    for j, col in enumerate(PAST_V2_EXTRA_COLS):
        df_dict[col] = out_arr[:, j]
    return pd.DataFrame(df_dict, columns=[*KEY_COLS, *PAST_V2_EXTRA_COLS])


def build_past_v2_feature_table(
    shard_path: Path,
    index_rows: np.ndarray,
    out_parquet: Path,
    *,
    existing_v1_parquet: Path | None = None,
    roi_cfg: dict[str, Any] | None = None,
) -> Path:
    """Build 43-column `PAST_V2_FEATURE_COLS` Parquet for ROI-filtered windows, reusing aligned v1 if given."""
    shard_dir = Path(shard_path)
    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    idx = np.asarray(index_rows, dtype=np.int64)
    if idx.ndim != 2 or idx.shape[1] != 3:
        raise ValueError(f"index_rows must have shape (N, 3) of (row, tc, slot), got {idx.shape}")
    if len(idx) == 0:
        keep_idx = idx
    else:
        rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
        valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
        in_roi = roi_mask(
            rel_xy[idx[:, 0], idx[:, 2], idx[:, 1], 0],
            rel_xy[idx[:, 0], idx[:, 2], idx[:, 1], 1],
            valid[idx[:, 0], idx[:, 2], idx[:, 1]],
            **(roi_cfg or {}),
        )
        keep_idx = idx[in_roi]

    extra_df = extract_past_v2_extra_shard(shard_dir, keep_idx)

    v1_df: pd.DataFrame | None = None
    if existing_v1_parquet is not None and Path(existing_v1_parquet).is_file():
        cand = pd.read_parquet(existing_v1_parquet)
        if set([*KEY_COLS, *PAST_FEATURE_COLS]).issubset(cand.columns) and len(cand) == len(extra_df):
            c_seq = cand["seq_id"].astype("string").reset_index(drop=True)
            c_trk = cand["track_id"].astype("string").reset_index(drop=True)
            c_ts = pd.to_numeric(cand["timestep"], errors="raise").astype(np.int64).reset_index(drop=True)
            if (
                c_seq.equals(extra_df["seq_id"].reset_index(drop=True))
                and c_trk.equals(extra_df["track_id"].reset_index(drop=True))
                and c_ts.equals(extra_df["timestep"].reset_index(drop=True))
            ):
                v1_df = cand[[*KEY_COLS, *PAST_FEATURE_COLS]].reset_index(drop=True)

    if v1_df is None:
        tmp_v1 = out_path.with_name(f".{out_path.stem}.v1_tmp.parquet")
        try:
            build_past_feature_table(shard_dir, idx, tmp_v1, roi_cfg=roi_cfg)
            v1_df = pd.read_parquet(tmp_v1)
        finally:
            tmp_v1.unlink(missing_ok=True)

    merged = pd.concat([v1_df.reset_index(drop=True), extra_df[list(PAST_V2_EXTRA_COLS)].reset_index(drop=True)], axis=1)
    merged = merged[[*KEY_COLS, *PAST_V2_FEATURE_COLS]]
    merged.to_parquet(out_path, index=False)
    return out_path
