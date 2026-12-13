"""Rule-based M1/M2/M3/M4/Oracle scoring and ROI/curvature ablations (Track 2)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

from tsum.features.curvature import (
    estimate_ego_kinematics_rows,
    estimate_ego_kinematics_shard,
    to_curved_lateral,
)
from tsum.schema import (
    BEV_X_MAX,
    BEV_X_MIN,
    BEV_Y_ABS,
    HZ,
    KEY_COLS,
    LANE_WIDTH,
    OBS_STEPS,
    PRED_COLS,
    PRED_STEPS,
    bev_obs_mask,
    roi_mask,
)

_INT_WITH_ZERO_DECIMALS = re.compile(r"^([+-]?\d+)\.0+$")
_SEHYUN_CACHE: dict[str, dict[str, Any]] = {}
_CHUNK_SIZE: int = 250_000


def normalize_id(value: Any) -> str:
    """Match PBL `common.normalize_id`: strip trailing `.0+` on numeric IDs only."""
    s = "" if value is None else str(value).strip()
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    return m.group(1) if m else s


def load_sehyun_modules(sehyun_dir: Path) -> dict[str, Any]:
    """Load `rules` and `baseline` from `sehyun_dir` without polluting `sys.modules`."""
    resolved = str(Path(sehyun_dir).expanduser().resolve())
    cached = _SEHYUN_CACHE.get(resolved)
    if cached is not None:
        return cached

    sdir = Path(resolved)
    saved_modules = {name: sys.modules.get(name) for name in ("common", "rules", "baseline")}
    sys.path.insert(0, resolved)
    try:
        for name in ("common", "rules", "baseline"):
            sys.modules.pop(name, None)
        loaded: dict[str, Any] = {}
        for name in ("common", "rules", "baseline"):
            fpath = sdir / f"{name}.py"
            if not fpath.is_file():
                continue
            spec = importlib.util.spec_from_file_location(name, fpath)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to load {fpath}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            loaded[name] = mod
    finally:
        if sys.path and sys.path[0] == resolved:
            sys.path.pop(0)
        for name, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev

    if "rules" not in loaded:
        raise FileNotFoundError(f"Missing rules.py under sehyun_dir={sdir}")
    _SEHYUN_CACHE[resolved] = loaded
    return loaded


def rule_candidates(past_xy: np.ndarray, fut_xy: np.ndarray, rules_mod: Any) -> np.ndarray:
    """Vectorized necessary condition for `rules.alarm_from_prediction == 1`."""
    xy = np.concatenate([past_xy, fut_xy], axis=1).astype(np.float64, copy=False)
    x = xy[..., 0]
    ad = np.abs(xy[..., 1])
    hw = float(rules_mod.DEFAULT_W) / 2.0
    before = np.logical_or.accumulate(ad > hw, axis=1)
    inside = (ad <= hw) & (x >= float(rules_mod.X_MIN)) & (x <= float(rules_mod.X_MAX))
    t_hi = min(xy.shape[1], OBS_STEPS + int(rules_mod.LABEL_FRAMES))
    t = np.arange(OBS_STEPS - 1, t_hi)
    return (inside[:, t] & before[:, t - 1]).any(axis=1)


def _score_chunk(
    past_xy: np.ndarray,
    fut_xy: np.ndarray,
    kappa: np.ndarray | None,
    rules_mod: Any,
    roi_valid: np.ndarray | None,
) -> np.ndarray:
    past = np.asarray(past_xy, dtype=np.float64).copy()
    fut = np.asarray(fut_xy, dtype=np.float64).copy()

    past_valid = np.isfinite(past).all(axis=-1)
    past[~bev_obs_mask(past, past_valid)] = np.nan

    if kappa is not None:
        k_col = kappa[:, None]
        past[..., 1] = to_curved_lateral(past[..., 0], past[..., 1], k_col)
        fut[..., 1] = to_curved_lateral(fut[..., 0], fut[..., 1], k_col)

    cand_mask = rule_candidates(past, fut, rules_mod)
    if roi_valid is not None:
        cand_mask &= np.asarray(roi_valid, dtype=bool)

    out = np.zeros(len(past), dtype=np.int8)
    alarm_fn = rules_mod.alarm_from_prediction
    for idx in np.flatnonzero(cand_mask):
        out[idx] = int(alarm_fn(past[idx], fut[idx]))
    return out


def score_m4_windows(
    past_xy: np.ndarray,
    fut_xy: np.ndarray,
    ego_pose_rows: np.ndarray,
    tc_arr: np.ndarray,
    sehyun_dir: Path,
    roi_valid: np.ndarray | None = None,
    *,
    apply_curvature: bool = True,
) -> np.ndarray:
    """Score windows with `rules.alarm_from_prediction`, optionally compensating curvature."""
    past_in = np.asarray(past_xy)
    fut_in = np.asarray(fut_xy)
    tcs = np.asarray(tc_arr, dtype=np.int64)
    n = len(past_in)
    if fut_in.shape[0] != n or len(tcs) != n:
        raise ValueError("past_xy, fut_xy, and tc_arr must have matching leading dimension")
    if n == 0:
        return np.zeros(0, dtype=np.int8)

    poses = np.asarray(ego_pose_rows)
    if poses.ndim == 2 and n == 1:
        poses = poses[None, :, :]
    if poses.shape[0] != n:
        raise ValueError(f"ego_pose_rows leading dim {poses.shape[0]} != {n}")

    roi_arr = None if roi_valid is None else np.asarray(roi_valid, dtype=bool)
    rules_mod = load_sehyun_modules(sehyun_dir)["rules"]
    out = np.zeros(n, dtype=np.int8)

    for lo in range(0, n, _CHUNK_SIZE):
        hi = min(n, lo + _CHUNK_SIZE)
        kappa = estimate_ego_kinematics_rows(poses[lo:hi], tcs[lo:hi])[2] if apply_curvature else None
        out[lo:hi] = _score_chunk(
            past_in[lo:hi],
            fut_in[lo:hi],
            kappa,
            rules_mod,
            None if roi_arr is None else roi_arr[lo:hi],
        )
    return out


def _build_non_frag_alarm_index(
    rel_xy: np.ndarray,
    valid: np.ndarray,
    agent_meta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replicate PBL `alarm_pred.alarm_index` excluding `object_category == 0`."""
    bev = {"x_min": BEV_X_MIN, "x_max": BEV_X_MAX, "y_abs": BEV_Y_ABS}
    # Vehicle types in schema._TYPE_NAMES: 0="vehicle", 4="bus"
    is_target_actor = np.isin(agent_meta[..., 0], (0, 4)) & (agent_meta[..., 1] != 0)
    rows_list: list[np.ndarray] = []
    for row in range(rel_xy.shape[0]):
        actors = is_target_actor[row]
        if not actors.any():
            continue
        xy = np.asarray(rel_xy[row], dtype=np.float64)
        mask = (
            valid[row]
            & actors[:, None]
            & (xy[..., 0] >= bev["x_min"])
            & (xy[..., 0] <= bev["x_max"])
            & (np.abs(xy[..., 1]) <= bev["y_abs"])
        )
        counts = np.pad(np.cumsum(mask, axis=1), ((0, 0), (1, 0)))
        in_win = counts[:, OBS_STEPS:] - counts[:, :-OBS_STEPS]
        slot_idx, t0_idx = np.nonzero(mask[:, OBS_STEPS - 1 :] & (in_win >= 10))
        if slot_idx.size:
            rows_list.append(
                np.column_stack([np.full(slot_idx.size, row, dtype=np.int64), t0_idx, slot_idx])
            )
    if not rows_list:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    idx = np.concatenate(rows_list, axis=0)
    return idx[:, 0], idx[:, 1], idx[:, 2]


def _const_velocity_batch(past_xy: np.ndarray, past_valid: np.ndarray, fit_steps: int = 10) -> np.ndarray:
    """Vectorized replica of `bevtraj.baselines.const_velocity` for fallback when `pred_cv.npy` is absent."""
    valid = past_valid[:, -fit_steps:]
    xy = np.where(valid[..., None], past_xy[:, -fit_steps:, :], 0.0).astype(np.float64)
    count = np.maximum(valid.sum(axis=-1, keepdims=True), 1)
    t = np.arange(OBS_STEPS - fit_steps, OBS_STEPS, dtype=np.float64)
    t_mean = np.where(valid, t, 0.0).sum(axis=-1, keepdims=True) / count
    centered = np.where(valid, t - t_mean, 0.0)
    ss = (centered ** 2).sum(axis=-1, keepdims=True)
    safe_ss = np.where(ss > 0.0, ss, 1.0)
    mean = xy.sum(axis=-2) / count
    slope = (xy * centered[..., None]).sum(axis=-2) / safe_ss
    future_t = np.arange(OBS_STEPS, OBS_STEPS + PRED_STEPS, dtype=np.float64) - t_mean
    pred = mean[:, None, :] + slope[:, None, :] * future_t[..., None]
    too_few = valid.sum(axis=-1) < 2
    return np.where(too_few[:, None, None], past_xy[:, -1:, :], pred).astype(np.float32)


def _normalize_id_series(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    return s.str.replace(_INT_WITH_ZERO_DECIMALS, r"\1", regex=True)


def _try_reuse_csv(
    candidates: list[Path],
    frame_df: pd.DataFrame,
    dest: Path,
) -> np.ndarray | None:
    """Reuse an existing PBL alarm CSV if verified aligned with `frame_df`."""
    key_cols = list(KEY_COLS)
    for src in candidates:
        if not src.is_file():
            continue
        df = pd.read_csv(src, dtype={"seq_id": str, "track_id": str})
        if not set(PRED_COLS).issubset(df.columns) or len(df) != len(frame_df):
            continue
        df = df[list(PRED_COLS)].copy()
        df["seq_id"] = _normalize_id_series(df["seq_id"])
        df["track_id"] = _normalize_id_series(df["track_id"])
        df["timestep"] = pd.to_numeric(df["timestep"], errors="coerce")
        df["alarm"] = pd.to_numeric(df["alarm"], errors="coerce")
        if df["timestep"].isna().any() or df["alarm"].isna().any():
            continue
        df["timestep"] = df["timestep"].astype(np.int64)
        df["alarm"] = df["alarm"].astype(np.int8)
        if not df[key_cols].reset_index(drop=True).equals(frame_df[key_cols].reset_index(drop=True)):
            merged = frame_df[key_cols].merge(df, on=key_cols, how="left", validate="one_to_one", sort=False)
            if merged["alarm"].isna().any():
                continue
            df = merged
        df.to_csv(dest, index=False)
        return df["alarm"].to_numpy(dtype=np.int8)
    return None


def _write_alarm_csv(frame_df: pd.DataFrame, alarm: np.ndarray, dest: Path) -> Path:
    frame_df.assign(alarm=np.asarray(alarm, dtype=np.int8)).to_csv(dest, index=False)
    return dest


def _score_m1_baseline(
    rel_xy: np.ndarray,
    valid: np.ndarray,
    row: np.ndarray,
    tc: np.ndarray,
    slot: np.ndarray,
    sehyun_dir: Path,
) -> np.ndarray:
    """Vectorized M1 rule baseline matching `alarm_score.py:120-133`."""
    base_mod = load_sehyun_modules(sehyun_dir).get("baseline")
    vel_w = int(getattr(base_mod, "VEL_WINDOW", 5))
    w = float(getattr(base_mod, "LANE_WIDTH", LANE_WIDTH))
    max_ahead = float(getattr(base_mod, "MAX_AHEAD", 30.0))
    horizon_s = float(getattr(base_mod, "HORIZON_S", 2.5))
    min_v_lat = float(getattr(base_mod, "MIN_V_LAT", 0.2))
    eps = float(getattr(base_mod, "EPS", 1e-9))

    n = len(row)
    out = np.zeros(n, dtype=np.int8)
    for lo in range(0, n, _CHUNK_SIZE):
        hi = min(n, lo + _CHUNK_SIZE)
        r_s, t_s, sl_s = row[lo:hi], tc[lo:hi], slot[lo:hi]
        xy = np.asarray(rel_xy[r_s, sl_s, t_s], dtype=np.float64)
        x, y = xy[:, 0], xy[:, 1]
        ok_now = np.asarray(valid[r_s, sl_s, t_s], dtype=bool) & np.isfinite(x) & np.isfinite(y)
        prev_t = np.maximum(t_s - vel_w, 0)
        in_bounds = (t_s - vel_w) >= 0
        y_prev = np.asarray(rel_xy[r_s, sl_s, prev_t, 1], dtype=np.float64)
        prev_ok = in_bounds & np.asarray(valid[r_s, sl_s, prev_t], dtype=bool) & np.isfinite(y_prev)
        v = np.where(y > 0.0, 1.0, -1.0) * (y_prev - y) / (vel_w / HZ)
        with np.errstate(divide="ignore", invalid="ignore"):
            hit = (
                ok_now
                & prev_ok
                & (w / 2.0 < np.abs(y))
                & (np.abs(y) < 1.5 * w)
                & (x >= 0.0)
                & (x <= max_ahead)
                & (v >= min_v_lat - eps)
                & ((np.abs(y) - w / 2.0) / np.where(v > 0.0, v, 1.0) <= horizon_s + eps)
            )
        out[lo:hi] = hit.astype(np.int8)
    return out


def run_m4_and_roi_ablations(cfg: dict[str, Any], split: str, out_dir: Path) -> dict[str, Path]:
    """Generate per-seed M3/M4 (+ROI) and M1/M2_CV/Oracle/Oracle+y_curv alarm CSVs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pbl = cfg["pbl"]
    data_root = Path(pbl.get("data_root", "~/pbl_data")).expanduser()
    cache_dir = Path(pbl["cache_dir"]).expanduser() if "cache_dir" in pbl else data_root / "cache" / "mf-a45ff522"
    shard_dir = cache_dir / split
    sehyun_dir = Path(pbl["sehyun_dir"]).expanduser()
    pbl_score_dir = sehyun_dir.parent
    alarm_dir = (
        Path(pbl["alarm_val_dir"]).expanduser()
        if "alarm_val_dir" in pbl and split == "val"
        else data_root / "runs" / "a1-e2-alarm-val" / "alarm" / split
    )
    seeds = tuple(int(s) for s in cfg.get("eval", {}).get("seeds", (0, 1, 2)))
    roi_cfg = dict(cfg.get("roi", {}))

    rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(shard_dir / "agent_meta.npy", mmap_mode="r")
    ego_pose = np.load(shard_dir / "ego_pose.npy", mmap_mode="r")
    seq_df = pd.read_parquet(shard_dir / "seq_ids.parquet")
    trk_df = pd.read_parquet(shard_dir / "track_ids.parquet")
    n_seq, n_slots, n_steps, _ = rel_xy.shape

    index_npy = alarm_dir / "index.npy"
    if index_npy.is_file():
        raw_idx = np.load(index_npy, mmap_mode="r")
        raw_r = np.asarray(raw_idx[:, 0], dtype=np.int64)
        raw_t0 = np.asarray(raw_idx[:, 1], dtype=np.int64)
        raw_s = np.asarray(raw_idx[:, 2], dtype=np.int64)
        keep = np.flatnonzero(agent_meta[raw_r, raw_s, 1] != 0)
        row, t0, slot = raw_r[keep], raw_t0[keep], raw_s[keep]
    else:
        keep = None
        row, t0, slot = _build_non_frag_alarm_index(rel_xy, valid, agent_meta)

    tc = t0 + (OBS_STEPS - 1)
    n = len(row)

    seq_lookup = np.empty(n_seq, dtype=object)
    seq_lookup[seq_df["row"].to_numpy(np.int64)] = [normalize_id(s) for s in seq_df["seq_id"]]
    tid_lookup = np.empty((n_seq, n_slots), dtype=object)
    tid_lookup[trk_df["row"].to_numpy(np.int64), trk_df["slot"].to_numpy(np.int64)] = [
        normalize_id(t) for t in trk_df["track_id"]
    ]
    frame_df = pd.DataFrame(
        {
            "seq_id": seq_lookup[row],
            "track_id": tid_lookup[row, slot],
            "timestep": tc.astype(np.int64),
        }
    )

    roi_valid = roi_mask(
        rel_xy[row, slot, tc, 0],
        rel_xy[row, slot, tc, 1],
        valid[row, slot, tc],
        **roi_cfg,
    )
    rules_mod = load_sehyun_modules(sehyun_dir)["rules"]
    _, _, kappa_shard = estimate_ego_kinematics_shard(ego_pose)
    kappa_win = kappa_shard[row, tc]

    def past_slice(lo: int, hi: int) -> np.ndarray:
        steps = t0[lo:hi, None] + np.arange(OBS_STEPS)
        return np.asarray(rel_xy[row[lo:hi, None], slot[lo:hi, None], steps], dtype=np.float64)

    def past_valid_slice(lo: int, hi: int) -> np.ndarray:
        steps = t0[lo:hi, None] + np.arange(OBS_STEPS)
        return np.asarray(valid[row[lo:hi, None], slot[lo:hi, None], steps], dtype=bool)

    outputs: dict[str, Path] = {}

    # 1. M1 baseline
    m1_path = out_dir / "alarm_m1.csv"
    if (
        _try_reuse_csv(
            [
                pbl_score_dir / "out" / "alarm_rule_baseline.csv",
                pbl_score_dir / "alarm_rule_baseline.csv",
                pbl_score_dir / "out" / "baseline" / "alarm.csv",
                pbl_score_dir / "sehyun_1202" / "alarm_baseline.csv",
            ],
            frame_df,
            m1_path,
        )
        is None
    ):
        _write_alarm_csv(frame_df, _score_m1_baseline(rel_xy, valid, row, tc, slot, sehyun_dir), m1_path)
    outputs["m1"] = m1_path

    # 2. M2 (CV + rule)
    m2_path = out_dir / "alarm_m2_cv.csv"
    if (
        _try_reuse_csv(
            [
                pbl_score_dir / "out" / "alarm_cv.csv",
                pbl_score_dir / "alarm_cv.csv",
                pbl_score_dir / "out" / "cv" / "alarm.csv",
            ],
            frame_df,
            m2_path,
        )
        is None
    ):
        pred_cv_npy = alarm_dir / "pred_cv.npy"
        pred_cv = np.load(pred_cv_npy, mmap_mode="r") if pred_cv_npy.is_file() else None
        m2_alarm = np.zeros(n, dtype=np.int8)
        for lo in range(0, n, _CHUNK_SIZE):
            hi = min(n, lo + _CHUNK_SIZE)
            p_chunk = past_slice(lo, hi)
            if pred_cv is not None:
                f_chunk = pred_cv[keep[lo:hi]] if keep is not None else pred_cv[lo:hi]
            else:
                v_chunk = bev_obs_mask(p_chunk, past_valid_slice(lo, hi))
                f_chunk = _const_velocity_batch(np.where(v_chunk[..., None], p_chunk, 0.0), v_chunk)
            m2_alarm[lo:hi] = _score_chunk(p_chunk, f_chunk, None, rules_mod, None)
        _write_alarm_csv(frame_df, m2_alarm, m2_path)
    outputs["m2_cv"] = m2_path

    # 3. Oracle & Oracle+y_curv (FUT masked only on steps >= T or ~valid, matching alarm_score.py:75-85)
    oracle_path = out_dir / "alarm_oracle.csv"
    oracle_curv_path = out_dir / "alarm_oracle_curv.csv"
    reused_oracle = _try_reuse_csv(
        [pbl_score_dir / "out" / "alarm_gt.csv", pbl_score_dir / "alarm_gt.csv"],
        frame_df,
        oracle_path,
    )
    oracle_alarm = reused_oracle if reused_oracle is not None else np.zeros(n, dtype=np.int8)
    oracle_curv_alarm = np.zeros(n, dtype=np.int8)
    for lo in range(0, n, _CHUNK_SIZE):
        hi = min(n, lo + _CHUNK_SIZE)
        p_chunk = past_slice(lo, hi)
        steps = tc[lo:hi, None] + 1 + np.arange(PRED_STEPS)
        inside = steps < n_steps
        steps_clamped = np.minimum(steps, n_steps - 1)
        ok = inside & np.asarray(valid[row[lo:hi, None], slot[lo:hi, None], steps_clamped], dtype=bool)
        f_chunk = np.asarray(rel_xy[row[lo:hi, None], slot[lo:hi, None], steps_clamped], dtype=np.float32)
        f_chunk[~ok] = np.nan
        if reused_oracle is None:
            oracle_alarm[lo:hi] = _score_chunk(p_chunk, f_chunk, None, rules_mod, None)
        oracle_curv_alarm[lo:hi] = _score_chunk(p_chunk, f_chunk, kappa_win[lo:hi], rules_mod, None)
    if reused_oracle is None:
        _write_alarm_csv(frame_df, oracle_alarm, oracle_path)
    _write_alarm_csv(frame_df, oracle_curv_alarm, oracle_curv_path)
    outputs["oracle"] = oracle_path
    outputs["oracle_curv"] = oracle_curv_path

    # 4. Per-seed M3, M3+ROI, M4, M4+ROI
    for seed in seeds:
        pred_npy = alarm_dir / f"pred_e2-p25-s{seed}.npy"
        m3_path = out_dir / f"alarm_m3_s{seed}.csv"
        m3_roi_path = out_dir / f"alarm_m3_roi_s{seed}.csv"
        m4_path = out_dir / f"alarm_m4_s{seed}.csv"
        m4_roi_path = out_dir / f"alarm_m4_roi_s{seed}.csv"

        reused_m3 = _try_reuse_csv(
            [
                pbl_score_dir / "out" / f"alarm_e2-p25-s{seed}.csv",
                pbl_score_dir / f"alarm_e2-p25-s{seed}.csv",
            ],
            frame_df,
            m3_path,
        )
        if not pred_npy.is_file():
            raise FileNotFoundError(f"Missing PBL E2 prediction array for seed {seed}: {pred_npy}")
        pred_e2 = np.load(pred_npy, mmap_mode="r")

        m3_alarm = reused_m3 if reused_m3 is not None else np.zeros(n, dtype=np.int8)
        m4_alarm = np.zeros(n, dtype=np.int8)
        for lo in range(0, n, _CHUNK_SIZE):
            hi = min(n, lo + _CHUNK_SIZE)
            p_chunk = past_slice(lo, hi)
            f_chunk = pred_e2[keep[lo:hi]] if keep is not None else pred_e2[lo:hi]
            if reused_m3 is None:
                m3_alarm[lo:hi] = _score_chunk(p_chunk, f_chunk, None, rules_mod, None)
            m4_alarm[lo:hi] = _score_chunk(p_chunk, f_chunk, kappa_win[lo:hi], rules_mod, None)

        if reused_m3 is None:
            _write_alarm_csv(frame_df, m3_alarm, m3_path)
        _write_alarm_csv(frame_df, (m3_alarm.astype(bool) & roi_valid).astype(np.int8), m3_roi_path)
        _write_alarm_csv(frame_df, m4_alarm, m4_path)
        _write_alarm_csv(frame_df, (m4_alarm.astype(bool) & roi_valid).astype(np.int8), m4_roi_path)

        outputs[f"m3_s{seed}"] = m3_path
        outputs[f"m3_roi_s{seed}"] = m3_roi_path
        outputs[f"m4_s{seed}"] = m4_path
        outputs[f"m4_roi_s{seed}"] = m4_roi_path

    return outputs
