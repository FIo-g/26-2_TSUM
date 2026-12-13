"""Frozen E2 3-seed feature summarizer (16 cols), 192d social embedding extractor, and dev M3 scorer."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch

from tsum.features.curvature import (
    estimate_ego_kinematics,
    estimate_ego_kinematics_shard,
    to_curved_lateral,
)
from tsum.models.m4_rule import load_sehyun_modules, normalize_id, rule_candidates
from tsum.schema import (
    BEV_X_MAX,
    BEV_X_MIN,
    BEV_Y_ABS,
    E2_FEATURE_COLS,
    KEY_COLS,
    LABEL_FRAMES,
    LANE_WIDTH,
    OBS_STEPS,
    PRED_COLS,
    PRED_STEPS,
    STAY_FRAMES,
    bev_obs_mask,
)

_INFER_BATCH: int = 512
_CHUNK_ROWS: int = 50_000
_IDX_1S: int = 9
_IDX_2S: int = 19
_IDX_25S: int = 24
_IDX_3S: int = 29


def _summarize_e2_batch(
    past_xy: np.ndarray,
    pred_seeds_xy: np.ndarray,
    cv_xy: np.ndarray,
    kappa: np.ndarray,
    rules_mod: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(B, 16)` `E2_FEATURE_COLS` and `(n_seeds, B)` M3 alarms cleanly in batch."""
    past = np.asarray(past_xy, dtype=np.float64)
    seeds_pred = np.asarray(pred_seeds_xy, dtype=np.float64)
    cv = np.asarray(cv_xy, dtype=np.float64)
    n_seeds, b, n_pred, _ = seeds_pred.shape
    hw = LANE_WIDTH / 2.0

    past_valid = np.isfinite(past).all(axis=-1)
    past_bev = past.copy()
    past_bev[~bev_obs_mask(past_bev, past_valid)] = np.nan

    past_yc = to_curved_lateral(past[..., 0], past[..., 1], kappa[:, None])
    past_ok = np.isfinite(past[..., 0]) & np.isfinite(past_yc)
    grid_p = np.broadcast_to(np.arange(past.shape[1]), (b, past.shape[1]))
    last_p = np.maximum(np.where(past_ok, grid_p, -1).max(axis=1), 0)[:, None]
    x_tc = np.where(past_ok.any(axis=1), np.take_along_axis(past[..., 0], last_p, axis=1)[:, 0], 0.0)
    y_curv_tc = np.where(past_ok.any(axis=1), np.take_along_axis(past_yc, last_p, axis=1)[:, 0], 0.0)

    mean_pred = seeds_pred.mean(axis=0)
    mean_yc = to_curved_lateral(mean_pred[..., 0], mean_pred[..., 1], kappa[:, None])
    cv_yc = to_curved_lateral(cv[..., 0], cv[..., 1], kappa[:, None])

    min_abs_y_curv_pred = np.abs(mean_yc[:, :LABEL_FRAMES]).min(axis=1)
    min_dist_to_bound_pred = min_abs_y_curv_pred - hw

    in_lane = np.abs(mean_yc) <= hw
    has_cross = in_lane.any(axis=1)
    first_k = np.argmax(in_lane, axis=1)
    t_cross_pred = np.where(has_cross, (first_k + 1).astype(np.float64), float(n_pred + 1))

    idx_arr = np.arange(b)
    x_at_cross_pred = np.where(has_cross, mean_pred[idx_arr, first_k, 0], x_tc)

    # Stay ratio over [k, min(PRED_STEPS, k + STAY_FRAMES + 1))
    step_grid = np.arange(n_pred)[None, :]
    stay_mask = (step_grid >= first_k[:, None]) & (step_grid < np.minimum(n_pred, first_k[:, None] + STAY_FRAMES + 1))
    stay_denom = np.maximum(stay_mask.sum(axis=1), 1)
    stay_ratio = (in_lane & stay_mask).sum(axis=1) / stay_denom
    stay_ratio_after_cross = np.where(has_cross, stay_ratio, 0.0)

    y_curv_pred_1s = np.abs(mean_yc[:, _IDX_1S])
    y_curv_pred_2s = np.abs(mean_yc[:, _IDX_2S])
    y_curv_pred_25s = np.abs(mean_yc[:, _IDX_25S])
    y_curv_pred_3s = np.abs(mean_yc[:, _IDX_3S])

    sign_tc = np.where(y_curv_tc >= 0.0, 1.0, -1.0)
    lat_shift_e2_25s = sign_tc * (y_curv_tc - mean_yc[:, _IDX_25S])
    e2_cv_y_diff_25s = sign_tc * (cv_yc[:, _IDX_25S] - mean_yc[:, _IDX_25S])
    e2_cv_y_diff_3s = sign_tc * (cv_yc[:, _IDX_3S] - mean_yc[:, _IDX_3S])

    # Curvature-compensated E2 rule vote + uncompensated M3 alarms per seed
    past_curv = past_bev.copy()
    past_curv[..., 1] = to_curved_lateral(past_curv[..., 0], past_curv[..., 1], kappa[:, None])

    curv_votes = np.zeros(b, dtype=np.float64)
    m3_alarms = np.zeros((n_seeds, b), dtype=np.int8)
    alarm_fn = rules_mod.alarm_from_prediction

    for s in range(n_seeds):
        fut_s = seeds_pred[s]
        fut_curv = fut_s.copy()
        fut_curv[..., 1] = to_curved_lateral(fut_curv[..., 0], fut_curv[..., 1], kappa[:, None])

        cand_curv = rule_candidates(past_curv, fut_curv, rules_mod)
        for i in np.flatnonzero(cand_curv):
            if alarm_fn(past_curv[i], fut_curv[i]):
                curv_votes[i] += 1.0

        cand_m3 = rule_candidates(past_bev, fut_s, rules_mod)
        for i in np.flatnonzero(cand_m3):
            m3_alarms[s, i] = int(alarm_fn(past_bev[i], fut_s[i]))

    e2_rule_alarm_vote = curv_votes / max(n_seeds, 1)

    def _seed_std(step_idx: int) -> np.ndarray:
        if n_seeds <= 1:
            return np.zeros(b, dtype=np.float64)
        pts = seeds_pred[:, :, step_idx, :]
        centered = pts - pts.mean(axis=0, keepdims=True)
        return np.sqrt(np.mean(np.sum(centered * centered, axis=-1), axis=0))

    seed_std_1s = _seed_std(_IDX_1S)
    seed_std_2s = _seed_std(_IDX_2S)
    seed_std_3s = _seed_std(_IDX_3S)

    cols = [
        min_abs_y_curv_pred, min_dist_to_bound_pred, t_cross_pred, x_at_cross_pred,
        stay_ratio_after_cross, y_curv_pred_1s, y_curv_pred_2s, y_curv_pred_25s,
        y_curv_pred_3s, lat_shift_e2_25s, e2_cv_y_diff_25s, e2_cv_y_diff_3s,
        e2_rule_alarm_vote, seed_std_1s, seed_std_2s, seed_std_3s,
    ]
    feats = np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)
    return feats, m3_alarms


def summarize_e2_predictions(
    past_xy: np.ndarray,
    pred_seeds_xy: np.ndarray,
    cv_xy: np.ndarray,
    ego_pose: np.ndarray,
    tc: int,
    sehyun_dir: Path,
) -> dict[str, float]:
    """Summarize 3-seed E2 forecasts + CV baseline into 16 `E2_FEATURE_COLS`."""
    _, _, kappa = estimate_ego_kinematics(ego_pose, tc)
    rules_mod = load_sehyun_modules(sehyun_dir)["rules"]
    feats, _ = _summarize_e2_batch(
        np.asarray(past_xy, dtype=np.float64)[None],
        np.asarray(pred_seeds_xy, dtype=np.float64)[:, None, :, :],
        np.asarray(cv_xy, dtype=np.float64)[None],
        np.array([kappa], dtype=np.float64),
        rules_mod,
    )
    return {
        col: float(val) if math.isfinite(float(val)) else 0.0
        for col, val in zip(E2_FEATURE_COLS, feats[0])
    }


def _load_pbl_helpers(repo_dir: Path) -> tuple[Any, Any, Any, Any]:
    repo_str = str(Path(repo_dir).expanduser().resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from bevtraj.baselines import const_velocity
    from bevtraj.dataset import select_neighbors
    from bevtraj.index import obs_mask
    from bevtraj.model import TrajModel

    return TrajModel, const_velocity, select_neighbors, obs_mask


def _load_traj_model(ckpt_path: Path, traj_cls: Any, torch_device: torch.device) -> tuple[Any, dict[str, Any]]:
    ckpt = torch.load(Path(ckpt_path).expanduser(), map_location="cpu", weights_only=True)
    hp_cfg = ckpt["hyper_parameters"]["cfg"]
    model = traj_cls(hp_cfg)
    raw_sd = ckpt["state_dict"]
    clean_sd = {k[6:] if k.startswith("model.") else k: v for k, v in raw_sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    model.to(torch_device).eval()
    return model, hp_cfg


def extract_e2_features_and_embeddings(
    cfg: dict[str, Any],
    shard_name: str,
    roi_index: np.ndarray,
    out_dir: Path,
    device: str = "cuda",
    *,
    dev_m3_out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Run frozen E2 inference on `(row, tc, slot)` windows, saving 16 features + 192d `float16` embeddings."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / f"features_e2_{shard_name}.parquet"
    emb_path = out_dir / f"emb_e2_{shard_name}.npy"

    idx = np.asarray(roi_index, dtype=np.int64)
    if idx.ndim != 2 or idx.shape[1] != 3:
        raise ValueError(f"roi_index must have shape (N, 3) of (row, tc, slot), got {idx.shape}")
    if len(idx) > 0 and int(idx[:, 1].min()) < OBS_STEPS - 1:
        raise ValueError(f"roi_index tc must be >= {OBS_STEPS - 1}, got min={int(idx[:, 1].min())}")

    pbl = cfg["pbl"]
    repo_dir = Path(pbl["repo_dir"]).expanduser()
    data_root = Path(pbl.get("data_root", "~/pbl_data")).expanduser()
    cache_dir = Path(pbl["cache_dir"]).expanduser() if "cache_dir" in pbl else data_root / "cache" / "mf-a45ff522"
    shard_dir = cache_dir / shard_name
    sehyun_dir = Path(pbl["sehyun_dir"]).expanduser()
    ckpt_paths = [Path(p).expanduser() for p in pbl["e2_ckpts"]]
    if not ckpt_paths:
        raise ValueError("cfg['pbl']['e2_ckpts'] must contain at least one checkpoint path")

    traj_cls, const_velocity, select_neighbors, obs_mask = _load_pbl_helpers(repo_dir)
    use_device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    torch_device = torch.device(use_device)

    models: list[Any] = []
    hp_cfg: dict[str, Any] = {}
    for cp in ckpt_paths:
        m, m_cfg = _load_traj_model(cp, traj_cls, torch_device)
        models.append(m)
        if not hp_cfg:
            hp_cfg = m_cfg

    d_model = int(hp_cfg.get("model", {}).get("d_model", 192))
    n_obs = int(hp_cfg.get("window", {}).get("obs_steps", OBS_STEPS))
    n_pred = int(hp_cfg.get("window", {}).get("pred_steps", PRED_STEPS))
    k_nbr = int(hp_cfg.get("window", {}).get("neighbors_k", 16))
    nbr_radius = float(hp_cfg.get("window", {}).get("neighbor_radius_m", 30.0))
    cv_fit_steps = int(hp_cfg.get("frozen", {}).get("cv_fit_steps", 10))
    bev_cfg = hp_cfg.get("preprocess", {}).get(
        "bev", {"x_min": BEV_X_MIN, "x_max": BEV_X_MAX, "y_abs": BEV_Y_ABS}
    )

    n = len(idx)
    if n == 0:
        empty_data: dict[str, Any] = {
            "seq_id": pd.Series([], dtype="string"),
            "track_id": pd.Series([], dtype="string"),
            "timestep": pd.Series([], dtype="int64"),
        }
        for col in E2_FEATURE_COLS:
            empty_data[col] = pd.Series([], dtype="float32")
        pd.DataFrame(empty_data).to_parquet(pq_path, index=False)
        emb_empty = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(0, d_model))
        emb_empty.flush()
        del emb_empty
        if dev_m3_out_dir is not None:
            dev_dir = Path(dev_m3_out_dir)
            dev_dir.mkdir(parents=True, exist_ok=True)
            empty_alarm = pd.DataFrame(columns=list(PRED_COLS))
            for s in range(len(models)):
                empty_alarm.to_csv(dev_dir / f"alarm_m3_dev_s{s}.csv", index=False)
        return pq_path, emb_path

    rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
    ego_pose = np.load(shard_dir / "ego_pose.npy", mmap_mode="r")
    seq_df = pd.read_parquet(shard_dir / "seq_ids.parquet")
    trk_df = pd.read_parquet(shard_dir / "track_ids.parquet")
    n_seq, n_slots, _, _ = rel_xy.shape

    row_arr, tc_arr, slot_arr = idx[:, 0], idx[:, 1], idx[:, 2]
    _, _, kappa_shard = estimate_ego_kinematics_shard(ego_pose)
    rules_mod = load_sehyun_modules(sehyun_dir)["rules"]

    emb_mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(n, d_model))
    feats_all = np.empty((n, len(E2_FEATURE_COLS)), dtype=np.float32)
    m3_alarms_all = np.empty((len(models), n), dtype=np.int8) if dev_m3_out_dir is not None else None

    captured_tokens: list[torch.Tensor] = []

    def _social_hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
        captured_tokens.append(out[:, 0].detach())

    hook_handle = models[0].social.register_forward_hook(_social_hook)
    try:
        for chunk_lo in range(0, n, _CHUNK_ROWS):
            chunk_hi = min(n, chunk_lo + _CHUNK_ROWS)
            m_chunk = chunk_hi - chunk_lo
            pred_seeds_chunk = np.empty((len(models), m_chunk, n_pred, 2), dtype=np.float32)
            cv_chunk = np.empty((m_chunk, n_pred, 2), dtype=np.float32)
            past_chunk = np.full((m_chunk, n_obs, 2), np.nan, dtype=np.float64)

            for b_lo in range(0, m_chunk, _INFER_BATCH):
                b_hi = min(m_chunk, b_lo + _INFER_BATCH)
                bs = b_hi - b_lo
                obs_xy_b = np.zeros((bs, k_nbr + 1, n_obs, 2), dtype=np.float32)
                obs_val_b = np.zeros((bs, k_nbr + 1, n_obs), dtype=bool)
                agent_pad_b = np.zeros((bs, k_nbr + 1), dtype=bool)
                time_pad_b = np.ones((bs, k_nbr + 1, n_obs), dtype=bool)
                cv_b = np.zeros((bs, n_pred, 2), dtype=np.float32)

                for j in range(bs):
                    g_idx = chunk_lo + b_lo + j
                    r_i, tc_i, a_i = int(row_arr[g_idx]), int(tc_arr[g_idx]), int(slot_arr[g_idx])
                    end_i = tc_i + 1
                    t0_i = end_i - n_obs

                    xy_tc = rel_xy[r_i, :, tc_i]
                    ok_tc = obs_mask(xy_tc, valid[r_i, :, tc_i], bev_cfg)
                    nbrs = select_neighbors(xy_tc, ok_tc, a_i, k_nbr, nbr_radius)
                    slots = np.r_[a_i, nbrs]

                    xy_win = rel_xy[r_i, slots, t0_i:end_i]
                    observed = obs_mask(xy_win, valid[r_i, slots, t0_i:end_i], bev_cfg)
                    n_s = slots.size
                    obs_xy_b[j, :n_s] = np.where(observed[..., None], xy_win, 0.0)
                    obs_val_b[j, :n_s] = observed
                    agent_pad_b[j, n_s:] = True
                    time_pad_b[j] = ~obs_val_b[j]
                    time_pad_b[j, agent_pad_b[j], -1] = False

                    past_chunk[b_lo + j] = np.where(observed[0, :, None], xy_win[0], np.nan)

                cv_b = const_velocity(obs_xy_b[:, 0], obs_val_b[:, 0], cv_fit_steps)
                cv_chunk[b_lo:b_hi] = cv_b
                inputs = {
                    "obs_xy": torch.from_numpy(obs_xy_b).to(torch_device),
                    "obs_valid": torch.from_numpy(obs_val_b).to(torch_device),
                    "time_pad": torch.from_numpy(time_pad_b).to(torch_device),
                    "agent_pad": torch.from_numpy(agent_pad_b).to(torch_device),
                    "cv": torch.from_numpy(cv_b).to(torch_device),
                }
                with torch.inference_mode():
                    for s_idx, model in enumerate(models):
                        if s_idx == 0:
                            captured_tokens.clear()
                        pred_t = model.predict(inputs)
                        pred_seeds_chunk[s_idx, b_lo:b_hi] = pred_t.detach().cpu().numpy()
                        if s_idx == 0:
                            tok = captured_tokens.pop()
                            emb_mm[chunk_lo + b_lo : chunk_lo + b_hi] = tok.cpu().numpy().astype(np.float16)

            chunk_feats, chunk_m3 = _summarize_e2_batch(
                past_chunk,
                pred_seeds_chunk,
                cv_chunk,
                kappa_shard[row_arr[chunk_lo:chunk_hi], tc_arr[chunk_lo:chunk_hi]],
                rules_mod,
            )
            feats_all[chunk_lo:chunk_hi] = chunk_feats.astype(np.float32)
            if m3_alarms_all is not None:
                m3_alarms_all[:, chunk_lo:chunk_hi] = chunk_m3
    finally:
        hook_handle.remove()

    emb_mm.flush()
    del emb_mm

    seq_lookup = np.empty(n_seq, dtype=object)
    seq_lookup[seq_df["row"].to_numpy(np.int64)] = [normalize_id(s) for s in seq_df["seq_id"]]
    tid_lookup = np.empty((n_seq, n_slots), dtype=object)
    tid_lookup[trk_df["row"].to_numpy(np.int64), trk_df["slot"].to_numpy(np.int64)] = [
        normalize_id(t) for t in trk_df["track_id"]
    ]

    key_dict: dict[str, Any] = {
        "seq_id": pd.Series(seq_lookup[row_arr], dtype="string"),
        "track_id": pd.Series(tid_lookup[row_arr, slot_arr], dtype="string"),
        "timestep": tc_arr.astype(np.int64),
    }
    df_dict = dict(key_dict)
    for j, col in enumerate(E2_FEATURE_COLS):
        df_dict[col] = feats_all[:, j]
    pd.DataFrame(df_dict, columns=[*KEY_COLS, *E2_FEATURE_COLS]).to_parquet(pq_path, index=False)

    if dev_m3_out_dir is not None and m3_alarms_all is not None:
        dev_dir = Path(dev_m3_out_dir)
        dev_dir.mkdir(parents=True, exist_ok=True)
        key_df = pd.DataFrame(key_dict, columns=list(KEY_COLS))
        for s_idx in range(len(models)):
            key_df.assign(alarm=m3_alarms_all[s_idx]).to_csv(
                dev_dir / f"alarm_m3_dev_s{s_idx}.csv", index=False
            )

    return pq_path, emb_path
