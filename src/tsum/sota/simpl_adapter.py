"""Pure-PyTorch SIMPL (IEEE RA-L 2024) AV2 SOTA adapter, No-Map ablation, and benchmark evaluator."""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
import torch  # noqa: E402

from tsum.eval.operating_point import _use_korean_font, _write_table_pair  # noqa: E402
from tsum.eval.pr_curve import _load_sehyun_ground_truth  # noqa: E402
from tsum.models.m4_rule import (  # noqa: E402
    _build_non_frag_alarm_index,
    load_sehyun_modules,
    normalize_id,
    rule_candidates,
)
from tsum.models.m5_lgbm import _normalize_series  # noqa: E402
from tsum.schema import (  # noqa: E402
    AV2_ATTRIBUTION,
    CURVE_DEG,
    CURVE_STEPS,
    LABEL_FRAMES,
    OBS_STEPS,
    PRED_STEPS,
    ROI_X_MAX,
    ROI_X_MIN,
    ROI_Y_ABS,
    bev_obs_mask,
    roi_mask,
)

SIMPL_OBS_LEN: int = 50
SIMPL_PRED_LEN: int = 60
SIMPL_SEG_LENGTH_M: float = 15.0
SIMPL_SEG_N_NODE: int = 10
SIMPL_FAR_DIST_M: float = 20.0
AV_MIN_HEADING_SPEED_MPS: float = 0.5

_CROSSABLE_MARKS = frozenset({
    "DASH_SOLID_YELLOW", "DASH_SOLID_WHITE", "DASHED_WHITE",
    "DASHED_YELLOW", "DOUBLE_DASH_YELLOW", "DOUBLE_DASH_WHITE",
})
_NONCROSS_MARKS = frozenset({
    "DOUBLE_SOLID_YELLOW", "DOUBLE_SOLID_WHITE", "SOLID_YELLOW",
    "SOLID_WHITE", "SOLID_DASH_WHITE", "SOLID_DASH_YELLOW", "SOLID_BLUE",
})


def _resample_polyline(pts: np.ndarray, n_pts: int) -> np.ndarray:
    """Uniformly resample 2D polyline `(M, 2)` by arclength to `(n_pts, 2)`."""
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros((n_pts, 2), dtype=np.float64)
    if len(arr) == 1:
        return np.repeat(arr, n_pts, axis=0)
    seg = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-8:
        return np.repeat(arr[:1], n_pts, axis=0)
    s_grid = np.linspace(0.0, total, n_pts)
    return np.column_stack([np.interp(s_grid, cum, arr[:, 0]), np.interp(s_grid, cum, arr[:, 1])])


def _extract_xy_list(pts_raw: Any) -> np.ndarray:
    if not pts_raw:
        return np.zeros((0, 2), dtype=np.float64)
    return np.array([[float(p["x"]), float(p["y"])] for p in pts_raw], dtype=np.float64)


def _lane_centerline_xy(lane: dict[str, Any]) -> np.ndarray:
    cl = _extract_xy_list(lane.get("centerline"))
    if len(cl) >= 2:
        return _resample_polyline(cl, 10)
    lb = _extract_xy_list(lane.get("left_lane_boundary"))
    rb = _extract_xy_list(lane.get("right_lane_boundary"))
    if len(lb) >= 2 and len(rb) >= 2:
        return 0.5 * (_resample_polyline(lb, 10) + _resample_polyline(rb, 10))
    return cl


def _padding_nn_1d(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Nearest-neighbor forward then backward fill matching SIMPL `padding_traj_nn`."""
    out = arr.copy()
    n = len(valid)
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return np.zeros_like(out)
    # Forward fill
    last = idx[0]
    for i in range(last + 1, n):
        if valid[i]:
            last = i
        else:
            out[i] = out[last]
    # Backward fill prefix before first valid
    if idx[0] > 0:
        out[: idx[0]] = out[idx[0]]
    return out


def _get_rpe_numpy(ctrs: np.ndarray, vecs: np.ndarray, radius: float = 100.0) -> np.ndarray:
    """Exact match to `AV2Dataset._get_rpe`: returns `(5, N, N)` float32."""
    c = np.asarray(ctrs, dtype=np.float64)
    v = np.asarray(vecs, dtype=np.float64)
    v_pos = c[None, :, :] - c[:, None, :]  # (N, N, 2)
    d_pos = np.linalg.norm(v_pos, axis=-1) * (2.0 / float(radius))

    v1 = v[None, :, :]  # (1, N, 2)
    v2 = v[:, None, :]  # (N, 1, 2)
    v1_n = np.linalg.norm(v1, axis=-1)
    v2_n = np.linalg.norm(v2, axis=-1)
    denom1 = v1_n * v2_n + 1e-10
    cos_a1 = (v1[..., 0] * v2[..., 0] + v1[..., 1] * v2[..., 1]) / denom1
    sin_a1 = (v1[..., 0] * v2[..., 1] - v1[..., 1] * v2[..., 0]) / denom1

    vp_n = np.linalg.norm(v_pos, axis=-1)
    denom2 = v1_n * vp_n + 1e-10
    cos_a2 = (v1[..., 0] * v_pos[..., 0] + v1[..., 1] * v_pos[..., 1]) / denom2
    sin_a2 = (v1[..., 0] * v_pos[..., 1] - v1[..., 1] * v_pos[..., 0]) / denom2

    rpe = np.stack([cos_a1, sin_a1, cos_a2, sin_a2, d_pos], axis=0)
    return np.nan_to_num(rpe, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _encode_mark(mark_str: Any) -> tuple[float, float, float]:
    s = str(mark_str or "NONE").upper()
    if s in _CROSSABLE_MARKS:
        return (1.0, 0.0, 0.0)
    if s in _NONCROSS_MARKS:
        return (0.0, 1.0, 0.0)
    return (0.0, 0.0, 1.0)


def _build_lane_graph_numpy(
    map_json: dict[str, Any],
    orig_seq: np.ndarray,
    rot_seq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact SIMPL `(N_l, 10, 16)` lanes, `lane_ctrs (N_l, 2)`, `lane_vecs (N_l, 2)`, and raw map_pts."""
    lane_segments = map_json.get("lane_segments") or {}
    lanes_list: list[np.ndarray] = []
    lane_ctrs: list[np.ndarray] = []
    lane_vecs: list[np.ndarray] = []
    map_pts_list: list[np.ndarray] = []

    for lane in lane_segments.values():
        cl_raw = _lane_centerline_xy(lane)
        if len(cl_raw) < 2:
            continue
        map_pts_list.append(cl_raw)
        seg = np.hypot(np.diff(cl_raw[:, 0]), np.diff(cl_raw[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total_len = float(cum[-1])
        if total_len <= 1e-6:
            continue
        num_segs = max(int(math.floor(total_len / SIMPL_SEG_LENGTH_M)), 1)
        ds = total_len / num_segs

        ltype_raw = str(lane.get("lane_type", "VEHICLE")).upper()
        lt = (1.0, 0.0, 0.0) if ltype_raw == "VEHICLE" else ((0.0, 1.0, 0.0) if ltype_raw == "BIKE" else (0.0, 0.0, 1.0))
        inter = 1.0 if bool(lane.get("is_intersection", False)) else 0.0
        cl_mark = _encode_mark(lane.get("left_lane_mark_type"))
        cr_mark = _encode_mark(lane.get("right_lane_mark_type"))
        has_l = 0.0 if lane.get("left_neighbor_id") is None else 1.0
        has_r = 0.0 if lane.get("right_neighbor_id") is None else 1.0
        static_attr = np.array([inter, *lt, *cl_mark, *cr_mark, has_l, has_r], dtype=np.float32)  # (12,)

        for i in range(num_segs):
            s_grid = np.linspace(i * ds, (i + 1) * ds, SIMPL_SEG_N_NODE + 1)
            pts = np.column_stack([np.interp(s_grid, cum, cl_raw[:, 0]), np.interp(s_grid, cum, cl_raw[:, 1])])
            ctrln = (pts - orig_seq) @ rot_seq
            anch_pos = ctrln.mean(axis=0)
            dv = ctrln[-1] - ctrln[0]
            dv_norm = float(math.hypot(dv[0], dv[1]))
            if dv_norm <= 1e-6:
                continue
            anch_vec = dv / dv_norm
            anch_rot = np.array([[anch_vec[0], -anch_vec[1]], [anch_vec[1], anch_vec[0]]], dtype=np.float64)
            ctrln_loc = (ctrln - anch_pos) @ anch_rot
            n_ctrs = (0.5 * (ctrln_loc[:-1] + ctrln_loc[1:])).astype(np.float32)  # (10, 2)
            n_vecs = (ctrln_loc[1:] - ctrln_loc[:-1]).astype(np.float32)  # (10, 2)
            attr_rep = np.broadcast_to(static_attr[None, :], (SIMPL_SEG_N_NODE, 12))
            lanes_list.append(np.concatenate([n_ctrs, n_vecs, attr_rep], axis=-1))
            lane_ctrs.append(anch_pos)
            lane_vecs.append(anch_vec)

    map_pts = np.concatenate(map_pts_list, axis=0) if map_pts_list else np.zeros((0, 2), dtype=np.float64)
    if not lanes_list:
        return (
            np.zeros((0, SIMPL_SEG_N_NODE, 16), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
            map_pts,
        )
    return (
        np.stack(lanes_list, axis=0).astype(np.float32),
        np.asarray(lane_ctrs, dtype=np.float64),
        np.asarray(lane_vecs, dtype=np.float64),
        map_pts,
    )


def _obj_type_onehot(obj_type: Any) -> np.ndarray:
    s = str(obj_type).strip().lower()
    out = np.zeros(7, dtype=np.float64)
    if s == "vehicle":
        out[0] = 1.0
    elif s == "pedestrian":
        out[1] = 1.0
    elif s == "motorcyclist":
        out[2] = 1.0
    elif s == "cyclist":
        out[3] = 1.0
    elif s == "bus":
        out[4] = 1.0
    elif s == "unknown":
        out[5] = 1.0
    else:
        out[6] = 1.0
    return out


def preprocess_av2_scenario_for_simpl(
    scen_dir: Path,
    seq_id: str,
    *,
    tc: int = 49,
    required_track_ids: set[str] | None = None,
    include_map: bool = True,
) -> dict[str, Any]:
    """Pure NumPy/Pandas/JSON preprocessing matching `SIMPL`'s AV2 tensor contract (0 `av2`/`shapely` deps)."""
    if tc < SIMPL_OBS_LEN - 1:
        raise ValueError(f"SIMPL requires tc >= {SIMPL_OBS_LEN - 1}, got {tc}")
    scen_dir = Path(scen_dir)
    pq_path = scen_dir / f"scenario_{seq_id}.parquet"
    map_path = scen_dir / f"log_map_archive_{seq_id}.json"
    df = pd.read_parquet(pq_path)
    df["track_id_norm"] = [normalize_id(t) for t in df["track_id"].astype(str)]
    df["timestep"] = pd.to_numeric(df["timestep"], errors="raise").astype(np.int64)

    t0 = int(tc) - (SIMPL_OBS_LEN - 1)
    obs_df = df[(df["timestep"] >= t0) & (df["timestep"] <= int(tc))]
    req_ids = {normalize_id(x) for x in (required_track_ids or set())}

    focal_raw = None
    if "focal_track_id" in df.columns and df["focal_track_id"].notna().any():
        focal_raw = normalize_id(df["focal_track_id"].dropna().iloc[0])

    # Load map points once for optional far-track filtering & HD-Map lane graph
    map_json = json.loads(map_path.read_text(encoding="utf-8")) if map_path.is_file() else {}
    map_pts_raw: list[np.ndarray] = []
    if include_map and map_json:
        for lane in (map_json.get("lane_segments") or {}).values():
            cl = _lane_centerline_xy(lane)
            if len(cl) > 0:
                map_pts_raw.append(cl)
    map_pts = np.concatenate(map_pts_raw, axis=0) if map_pts_raw else np.zeros((0, 2), dtype=np.float64)

    # Group tracks observed at tc, ordering [focal, AV, scored, unscored, frag]
    grouped: dict[str, pd.DataFrame] = {}
    for tid, sub in obs_df.groupby("track_id_norm", sort=False):
        if int(tc) in set(sub["timestep"].tolist()):
            grouped[str(tid)] = sub.sort_values("timestep")

    if "AV" not in grouped:
        raise ValueError(f"Scenario {seq_id} missing AV track at tc={tc}")

    focal_tid = focal_raw if (focal_raw in grouped and focal_raw != "AV") else None
    scored, unscored, frags = [], [], []
    for tid, sub in grouped.items():
        if tid in (focal_tid, "AV"):
            continue
        cat = int(sub["object_category"].iloc[0]) if "object_category" in sub.columns else 2
        if cat == 3 and focal_tid is None:
            focal_tid = tid
        elif cat == 2:
            scored.append(tid)
        elif cat == 1:
            unscored.append(tid)
        else:
            frags.append(tid)

    if focal_tid is None:
        if scored:
            focal_tid = scored.pop(0)
        elif unscored:
            focal_tid = unscored.pop(0)
        else:
            focal_tid = "AV"

    ordered_tids: list[str] = []
    for tid in ([focal_tid, "AV"] if focal_tid != "AV" else ["AV"]) + scored + unscored + frags:
        if tid not in ordered_tids:
            ordered_tids.append(tid)

    pos_list, ang_list, vel_list, type_list, flag_list, kept_tids = [], [], [], [], [], []
    for tid in ordered_tids:
        sub = grouped[tid]
        cat = int(sub["object_category"].iloc[0]) if "object_category" in sub.columns else 2
        rel_ts = sub["timestep"].to_numpy(dtype=np.int64) - t0
        pts = sub[["position_x", "position_y"]].to_numpy(dtype=np.float64)

        if (
            tid not in (focal_tid, "AV")
            and tid not in req_ids
            and cat in (0, 1)
            and len(map_pts) > 0
        ):
            # Fast bounding-box / min-dist check matching SIMPL FAR_DIST_THRES=20m
            d_min = float(np.linalg.norm(pts[:, None, :] - map_pts[None, :, :], axis=-1).min())
            if d_min > SIMPL_FAR_DIST_M:
                continue

        has_flag = np.zeros(SIMPL_OBS_LEN, dtype=np.float64)
        has_flag[rel_ts] = 1.0
        valid_b = has_flag > 0.5

        pos_raw = np.zeros((SIMPL_OBS_LEN, 2), dtype=np.float64)
        pos_raw[rel_ts] = pts
        pos_pad = _padding_nn_1d(pos_raw, valid_b)

        ang_raw = np.zeros(SIMPL_OBS_LEN, dtype=np.float64)
        ang_raw[rel_ts] = sub["heading"].to_numpy(dtype=np.float64)
        ang_pad = _padding_nn_1d(ang_raw, valid_b)

        vel_pad = np.zeros((SIMPL_OBS_LEN, 2), dtype=np.float64)
        if {"velocity_x", "velocity_y"}.issubset(sub.columns):
            vel_pad[rel_ts] = sub[["velocity_x", "velocity_y"]].to_numpy(dtype=np.float64)

        otype = _obj_type_onehot(sub["object_type"].iloc[0] if "object_type" in sub.columns else "vehicle")
        t_arr = np.zeros((SIMPL_OBS_LEN, 7), dtype=np.float64)
        t_arr[rel_ts] = otype

        pos_list.append(pos_pad)
        ang_list.append(ang_pad)
        vel_list.append(vel_pad)
        type_list.append(t_arr)
        flag_list.append(has_flag)
        kept_tids.append(tid)

    trajs_pos = np.asarray(pos_list, dtype=np.float64)  # (N_a, 50, 2)
    trajs_ang = np.asarray(ang_list, dtype=np.float64)  # (N_a, 50)
    trajs_vel = np.asarray(vel_list, dtype=np.float64)  # (N_a, 50, 2)
    trajs_type = np.asarray(type_list, dtype=np.float64)  # (N_a, 50, 7)
    has_flags = np.asarray(flag_list, dtype=np.float64)  # (N_a, 50)

    av_idx = kept_tids.index("AV")
    av_tc_xy = trajs_pos[av_idx, -1].copy()
    av_tc_heading = float(trajs_ang[av_idx, -1])

    # Scene normalization wrt actor 0 at obs_len - 1
    orig_seq = trajs_pos[0, -1].copy()
    theta_seq = float(trajs_ang[0, -1])
    rot_seq = np.array([
        [math.cos(theta_seq), -math.sin(theta_seq)],
        [math.sin(theta_seq), math.cos(theta_seq)],
    ], dtype=np.float64)

    pos_scene = (trajs_pos - orig_seq) @ rot_seq
    ang_scene = trajs_ang - theta_seq
    vel_scene = trajs_vel @ rot_seq

    # Actor-local normalization
    n_a = len(kept_tids)
    pos_act = np.empty_like(pos_scene)
    ang_act = np.empty_like(ang_scene)
    vel_act = np.empty_like(vel_scene)
    trajs_ctrs = np.empty((n_a, 2), dtype=np.float64)
    trajs_vecs = np.empty((n_a, 2), dtype=np.float64)
    for i in range(n_a):
        orig_a = pos_scene[i, -1]
        th_a = float(ang_scene[i, -1])
        c_a, s_a = math.cos(th_a), math.sin(th_a)
        rot_a = np.array([[c_a, -s_a], [s_a, c_a]], dtype=np.float64)
        pos_act[i] = (pos_scene[i] - orig_a) @ rot_a
        ang_act[i] = ang_scene[i] - th_a
        vel_act[i] = vel_scene[i] @ rot_a
        trajs_ctrs[i] = orig_a
        trajs_vecs[i] = (c_a, s_a)

    disp = np.zeros_like(pos_act)
    disp[:, 1:, :] = pos_act[:, 1:, :] - pos_act[:, :-1, :]
    ang_cs = np.stack([np.cos(ang_act), np.sin(ang_act)], axis=-1)
    act_feat = np.concatenate([disp, ang_cs, vel_act, trajs_type, has_flags[..., None]], axis=-1)  # (N_a, 50, 14)
    actors = np.transpose(act_feat, (0, 2, 1))[..., 2:].astype(np.float32)  # (N_a, 14, 48)

    if include_map and map_json:
        lanes, lane_ctrs, lane_vecs, _ = _build_lane_graph_numpy(map_json, orig_seq, rot_seq)
    else:
        lanes = np.zeros((0, SIMPL_SEG_N_NODE, 16), dtype=np.float32)
        lane_ctrs = np.zeros((0, 2), dtype=np.float64)
        lane_vecs = np.zeros((0, 2), dtype=np.float64)

    scene_ctrs = np.concatenate([trajs_ctrs, lane_ctrs], axis=0) if len(lane_ctrs) > 0 else trajs_ctrs
    scene_vecs = np.concatenate([trajs_vecs, lane_vecs], axis=0) if len(lane_vecs) > 0 else trajs_vecs
    rpe_scene = _get_rpe_numpy(scene_ctrs, scene_vecs)

    return {
        "seq_id": seq_id,
        "tc": int(tc),
        "actors": actors,
        "lanes": lanes,
        "rpe_scene": rpe_scene,
        "trajs_tid": kept_tids,
        "trajs_ctrs": trajs_ctrs,
        "trajs_vecs": trajs_vecs,
        "orig_seq": orig_seq,
        "rot_seq": rot_seq,
        "av_idx": av_idx,
        "av_tc_xy": av_tc_xy,
        "av_tc_heading": av_tc_heading,
    }


def collate_simpl_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate preprocessed SIMPL samples into a batched dict ready for `simpl_forward_flexible`."""
    actor_idcs: list[torch.Tensor] = []
    lane_idcs: list[torch.Tensor] = []
    a_off = 0
    l_off = 0
    for s in samples:
        na = int(s["actors"].shape[0])
        nl = int(s["lanes"].shape[0])
        actor_idcs.append(torch.arange(a_off, a_off + na, dtype=torch.long))
        lane_idcs.append(torch.arange(l_off, l_off + nl, dtype=torch.long))
        a_off += na
        l_off += nl

    actors = torch.from_numpy(np.concatenate([s["actors"] for s in samples], axis=0))
    lanes_nonempty = [s["lanes"] for s in samples if s["lanes"].shape[0] > 0]
    lanes = (
        torch.from_numpy(np.concatenate(lanes_nonempty, axis=0))
        if lanes_nonempty
        else torch.zeros((0, SIMPL_SEG_N_NODE, 16), dtype=torch.float32)
    )
    rpe = [{"scene": torch.from_numpy(s["rpe_scene"]), "scene_mask": None} for s in samples]
    return {
        "ACTORS": actors,
        "ACTOR_IDCS": actor_idcs,
        "LANES": lanes,
        "LANE_IDCS": lane_idcs,
        "RPE": rpe,
        "SAMPLES": samples,
    }


def simpl_forward_flexible(
    model: Any,
    batch: dict[str, Any],
    *,
    no_map: bool = False,
    device: str | torch.device = "cpu",
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run SIMPL safely across HD-Map, 1-lane squeeze edge cases, and 0-lane No-Map ablation."""
    dev = torch.device(device)
    actors = batch["ACTORS"].to(dev, non_blocking=True)
    actor_idcs = [idx.to(dev, non_blocking=True) for idx in batch["ACTOR_IDCS"]]
    lanes_in = batch["LANES"].to(dev, non_blocking=True)
    lane_idcs = [idx.to(dev, non_blocking=True) for idx in batch["LANE_IDCS"]]
    rpe_list = [
        {"scene": r["scene"].to(dev, non_blocking=True), "scene_mask": r["scene_mask"]}
        for r in batch["RPE"]
    ]

    act_emb = model.actor_net(actors)
    if act_emb.ndim == 1:
        act_emb = act_emb.unsqueeze(0)
    act_proj = model.fusion_net.proj_actor(act_emb)

    has_lanes = (not no_map) and (lanes_in.shape[0] > 0)
    if has_lanes:
        lane_emb = model.lane_net(lanes_in)
        if lane_emb.ndim == 1:  # guard SIMPL PointAggregateBlock .squeeze() when N_lane == 1
            lane_emb = lane_emb.unsqueeze(0)
        lane_proj = model.fusion_net.proj_lane(lane_emb)
    else:
        lane_proj = act_proj.new_zeros((0, act_proj.shape[-1]))

    actors_fused: list[torch.Tensor] = []
    for a_idx, l_idx, rpes in zip(actor_idcs, lane_idcs, rpe_list):
        a_tok = act_proj[a_idx]
        if has_lanes and len(l_idx) > 0:
            l_tok = lane_proj[l_idx]
            tokens = torch.cat([a_tok, l_tok], dim=0)
            rpe_t = rpes["scene"]
        else:
            tokens = a_tok
            n_a = len(a_idx)
            rpe_t = rpes["scene"][:, :n_a, :n_a]
        rpe_proj = model.fusion_net.proj_rpe_scene(rpe_t.permute(1, 2, 0))
        if tokens.shape[0] == 1:
            # Guard SftLayer .squeeze() bug when a synthetic scene has only 1 token
            out_tok = tokens
        else:
            out_tok, _ = model.fusion_net.fuse_scene(tokens, rpe_proj, rpes["scene_mask"])
            if out_tok.ndim == 1:
                out_tok = out_tok.unsqueeze(0)
        actors_fused.append(out_tok[: len(a_idx)])

    fused_cat = torch.cat(actors_fused, dim=0)
    out = model.pred_net(fused_cat, actor_idcs)
    return out[0], out[1]


def invert_actor_trajs_to_city(
    reg_actor: np.ndarray,
    trajs_ctrs: np.ndarray,
    trajs_vecs: np.ndarray,
    orig_seq: np.ndarray,
    rot_seq: np.ndarray,
) -> np.ndarray:
    """Invert SIMPL actor-local `(N_a, K, T, 2)` predictions back to AV2 city coordinates."""
    reg = np.asarray(reg_actor, dtype=np.float64)
    ctrs = np.asarray(trajs_ctrs, dtype=np.float64)
    vecs = np.asarray(trajs_vecs, dtype=np.float64)
    r_seq_t = np.asarray(rot_seq, dtype=np.float64).T
    orig = np.asarray(orig_seq, dtype=np.float64)

    n_a = reg.shape[0]
    city = np.empty_like(reg, dtype=np.float64)
    for i in range(n_a):
        vx, vy = float(vecs[i, 0]), float(vecs[i, 1])
        r_act_t = np.array([[vx, vy], [-vy, vx]], dtype=np.float64)
        p_scene = reg[i] @ r_act_t + ctrs[i]
        city[i] = p_scene @ r_seq_t + orig
    return city


def project_city_to_causal_av_ego_frame(
    target_city: np.ndarray,
    av_city_pred: np.ndarray,
    av_tc_xy: np.ndarray,
    av_tc_heading: float,
) -> np.ndarray:
    """Project `(..., T, 2)` target city coordinates into SIMPL's causal predicted AV ego frame `(..., T, 2)`."""
    tgt = np.asarray(target_city, dtype=np.float64)
    av_p = np.asarray(av_city_pred, dtype=np.float64)
    prev_p = np.vstack([np.asarray(av_tc_xy, dtype=np.float64)[None, :], av_p[:-1]])
    dxy = av_p - prev_p
    spd = np.hypot(dxy[:, 0], dxy[:, 1]) * 10.0  # 10 Hz
    headings = np.empty(len(av_p), dtype=np.float64)
    cur_h = float(av_tc_heading)
    for t in range(len(av_p)):
        if spd[t] >= AV_MIN_HEADING_SPEED_MPS:
            cur_h = float(math.atan2(dxy[t, 1], dxy[t, 0]))
        headings[t] = cur_h

    cos_h = np.cos(headings)
    sin_h = np.sin(headings)
    dx = tgt[..., 0] - av_p[:, 0]
    dy = tgt[..., 1] - av_p[:, 1]
    x_rel = cos_h * dx + sin_h * dy
    y_rel = -sin_h * dx + cos_h * dy
    return np.stack([x_rel, y_rel], axis=-1)


def load_pretrained_simpl(simpl_repo_dir: Path, ckpt_path: Path, device: str = "cuda") -> Any:
    """Load official pretrained AV2 SIMPL model from isolated repo directory."""
    repo_str = str(Path(simpl_repo_dir).expanduser().resolve())
    saved_path = list(sys.path)
    sys.path.insert(0, repo_str)
    try:
        from config.simpl_av2_cfg import AdvCfg  # type: ignore
        from simpl.simpl import Simpl  # type: ignore

        dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        cfg = AdvCfg().get_net_cfg()
        model = Simpl(cfg, dev).to(dev)
        ckpt = torch.load(str(Path(ckpt_path).expanduser().resolve()), map_location=dev, weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        cleaned = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(cleaned, strict=True)
        model.eval()
        return model
    finally:
        sys.path[:] = saved_path


def _load_target_windows_at_timesteps(
    cache_val_dir: Path,
    alarm_val_dir: Path | None,
    eval_timesteps: Sequence[int],
    limit_seqs: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, str], dict[tuple[int, int], str]]:
    """Return filtered `(row, tc, slot)` windows for `eval_timesteps` and ID lookups."""
    rel_xy = np.load(cache_val_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(cache_val_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(cache_val_dir / "agent_meta.npy", mmap_mode="r")
    seq_df = pd.read_parquet(cache_val_dir / "seq_ids.parquet")
    trk_df = pd.read_parquet(cache_val_dir / "track_ids.parquet")

    if alarm_val_dir is not None and (alarm_val_dir / "index.npy").is_file():
        raw = np.load(alarm_val_dir / "index.npy", mmap_mode="r")
        r = np.asarray(raw[:, 0], dtype=np.int64)
        t0 = np.asarray(raw[:, 1], dtype=np.int64)
        s = np.asarray(raw[:, 2], dtype=np.int64)
        keep = np.flatnonzero(agent_meta[r, s, 1] != 0)
        r, t0, s = r[keep], t0[keep], s[keep]
    else:
        r, t0, s = _build_non_frag_alarm_index(rel_xy, valid, agent_meta)

    tc = t0 + (OBS_STEPS - 1)
    ts_set = np.asarray(sorted({int(x) for x in eval_timesteps}), dtype=np.int64)
    mask = np.isin(tc, ts_set)
    if limit_seqs is not None and int(limit_seqs) > 0:
        mask &= r < int(limit_seqs)

    seq_lut = {int(row): normalize_id(sid) for row, sid in zip(seq_df["row"], seq_df["seq_id"])}
    trk_lut = {
        (int(row), int(sl)): normalize_id(tid)
        for row, sl, tid in zip(trk_df["row"], trk_df["slot"], trk_df["track_id"])
    }
    return r[mask], tc[mask], s[mask], seq_lut, trk_lut


def run_simpl_inference_with_model(
    model: Any,
    av2_val_dir: Path,
    cache_val_dir: Path,
    alarm_val_dir: Path | None,
    out_dir: Path,
    *,
    eval_timesteps: Sequence[int] = (49,),
    map_mode: str = "both",
    batch_size: int = 32,
    device: str = "cuda",
    limit_seqs: int | None = None,
    num_workers: int = 4,
    latency_n_scenes: int = 128,
) -> dict[str, Path]:
    """Run SIMPL inference for `(HD-Map, No-Map)` over `eval_timesteps`, saving compact `.npz` + latency JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = model.to(dev)
    model.eval()

    rows, tcs, slots, seq_lut, trk_lut = _load_target_windows_at_timesteps(
        Path(cache_val_dir), alarm_val_dir, eval_timesteps, limit_seqs=limit_seqs
    )
    n_win = len(rows)

    # Group window indices by (row, tc) for symmetric 1-forward-pass-per-scene inference
    scene_groups: dict[tuple[int, int], list[int]] = {}
    for w_idx in range(n_win):
        scene_groups.setdefault((int(rows[w_idx]), int(tcs[w_idx])), []).append(w_idx)
    group_keys = sorted(scene_groups.keys())

    modes_to_run = ("hdmap", "nomap") if map_mode == "both" else (map_mode,)
    outputs: dict[str, Path] = {}
    latency_info: dict[str, Any] = {
        "n_windows": int(n_win),
        "n_scene_steps": len(group_keys),
        "eval_timesteps": [int(x) for x in eval_timesteps],
        "simpl_params": int(sum(p.numel() for p in model.parameters())),
        "device": str(dev),
    }

    for mode in modes_to_run:
        include_map = mode == "hdmap"
        pred_city = np.full((n_win, 6, PRED_STEPS, 2), np.nan, dtype=np.float32)
        pred_probs = np.zeros((n_win, 6), dtype=np.float32)
        av_pred_city = np.full((n_win, PRED_STEPS, 2), np.nan, dtype=np.float32)
        av_tc_xy_arr = np.zeros((n_win, 2), dtype=np.float64)
        av_tc_h_arr = np.zeros((n_win,), dtype=np.float64)
        matched_mask = np.zeros(n_win, dtype=bool)

        def _prep_one(key: tuple[int, int]) -> tuple[tuple[int, int], dict[str, Any]]:
            r_i, tc_i = key
            sid = seq_lut[r_i]
            req = {trk_lut[(r_i, int(slots[wi]))] for wi in scene_groups[key]}
            s_obj = preprocess_av2_scenario_for_simpl(
                Path(av2_val_dir) / sid, sid, tc=tc_i, required_track_ids=req, include_map=include_map
            )
            return key, s_obj

        t_wall_start = time.perf_counter()
        gpu_time_s = 0.0
        n_batches = 0
        lat_sample_objs: list[dict[str, Any]] = []
        lat_preproc_s: list[float] = []

        with torch.no_grad(), ThreadPoolExecutor(max_workers=max(int(num_workers), 1)) as pool:
            for b0 in range(0, len(group_keys), max(int(batch_size), 1)):
                b_keys = group_keys[b0 : b0 + max(int(batch_size), 1)]
                t_p0 = time.perf_counter()
                prepped = list(pool.map(_prep_one, b_keys))
                t_p1 = time.perf_counter()
                if len(lat_sample_objs) < latency_n_scenes:
                    lat_preproc_s.append((t_p1 - t_p0) / max(len(b_keys), 1))
                    for _, s_obj in prepped:
                        if len(lat_sample_objs) < latency_n_scenes:
                            lat_sample_objs.append(s_obj)

                samples = [s_obj for _, s_obj in prepped]
                batch = collate_simpl_samples(samples)

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_g0 = time.perf_counter()
                res_cls, res_reg = simpl_forward_flexible(model, batch, no_map=not include_map, device=dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                gpu_time_s += time.perf_counter() - t_g0
                n_batches += 1

                for (key, s_obj), cls_t, reg_t in zip(prepped, res_cls, res_reg):
                    cls_np = cls_t.detach().cpu().numpy().astype(np.float32)  # (N_a, 6)
                    reg_np = reg_t.detach().cpu().numpy()[:, :, :PRED_STEPS, :2]  # (N_a, 6, 30, 2)
                    city_all = invert_actor_trajs_to_city(
                        reg_np, s_obj["trajs_ctrs"], s_obj["trajs_vecs"], s_obj["orig_seq"], s_obj["rot_seq"]
                    )
                    av_i = int(s_obj["av_idx"])
                    av_top1 = int(np.argmax(cls_np[av_i]))
                    av_traj = city_all[av_i, av_top1].astype(np.float32)
                    tid_to_idx = {tid: idx for idx, tid in enumerate(s_obj["trajs_tid"])}

                    for wi in scene_groups[key]:
                        tid = trk_lut[(key[0], int(slots[wi]))]
                        a_idx = tid_to_idx.get(tid)
                        if a_idx is None:
                            continue
                        pred_city[wi] = city_all[a_idx].astype(np.float32)
                        pred_probs[wi] = cls_np[a_idx]
                        av_pred_city[wi] = av_traj
                        av_tc_xy_arr[wi] = s_obj["av_tc_xy"]
                        av_tc_h_arr[wi] = s_obj["av_tc_heading"]
                        matched_mask[wi] = True

        # Dedicated batch=1 and batch=32 GPU & single-thread E2E latency micro-benchmark
        gpu_b1_ms = float("nan")
        gpu_b32_ms = float("nan")
        e2e_b1_ms = float("nan")
        if lat_sample_objs:
            with torch.no_grad():
                # Warmup
                for s_obj in lat_sample_objs[: min(5, len(lat_sample_objs))]:
                    _ = simpl_forward_flexible(model, collate_simpl_samples([s_obj]), no_map=not include_map, device=dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                n_b1 = min(64, len(lat_sample_objs))
                t0_b1 = time.perf_counter()
                for s_obj in lat_sample_objs[:n_b1]:
                    _ = simpl_forward_flexible(model, collate_simpl_samples([s_obj]), no_map=not include_map, device=dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                gpu_b1_ms = 1000.0 * (time.perf_counter() - t0_b1) / n_b1

                b32_sub = lat_sample_objs[: min(32, len(lat_sample_objs))]
                b32_col = collate_simpl_samples(b32_sub)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0_b32 = time.perf_counter()
                for _ in range(3):
                    _ = simpl_forward_flexible(model, b32_col, no_map=not include_map, device=dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                gpu_b32_ms = 1000.0 * (time.perf_counter() - t0_b32) / (3 * len(b32_sub))

                # Single-thread end-to-end (CPU preprocess + collate + GPU forward)
                n_e2e = min(32, len(group_keys))
                t0_e2e = time.perf_counter()
                for key in group_keys[:n_e2e]:
                    _, s_obj = _prep_one(key)
                    _ = simpl_forward_flexible(model, collate_simpl_samples([s_obj]), no_map=not include_map, device=dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                e2e_b1_ms = 1000.0 * (time.perf_counter() - t0_e2e) / n_e2e

        npz_path = out_dir / f"simpl_{mode}_preds.npz"
        np.savez_compressed(
            npz_path,
            row=rows,
            tc=tcs,
            slot=slots,
            pred_city=pred_city,
            pred_probs=pred_probs,
            av_pred_city=av_pred_city,
            av_tc_xy=av_tc_xy_arr,
            av_tc_heading=av_tc_h_arr,
            matched=matched_mask,
        )
        outputs[f"{mode}_npz"] = npz_path
        latency_info[mode] = {
            "wall_total_s": round(time.perf_counter() - t_wall_start, 2),
            "gpu_total_s": round(gpu_time_s, 2),
            "matched_windows": int(matched_mask.sum()),
            "total_windows": int(n_win),
            "gpu_ms_per_scene_b1": round(gpu_b1_ms, 3),
            "gpu_ms_per_scene_b32": round(gpu_b32_ms, 3),
            "e2e_ms_per_scene_b1": round(e2e_b1_ms, 3),
        }

    lat_path = out_dir / "simpl_latency.json"
    lat_path.write_text(json.dumps(latency_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    outputs["latency_json"] = lat_path
    return outputs


def run_simpl_inference(
    av2_val_dir: Path,
    cache_val_dir: Path,
    ckpt_path: Path,
    simpl_repo_dir: Path,
    out_dir: Path,
    *,
    alarm_val_dir: Path | None = None,
    eval_timesteps: Sequence[int] = (49,),
    map_mode: str = "both",
    batch_size: int = 32,
    device: str = "cuda",
    limit_seqs: int | None = None,
    num_workers: int = 4,
) -> dict[str, Path]:
    """Load official pretrained SIMPL checkpoint and execute inference over `eval_timesteps`."""
    model = load_pretrained_simpl(simpl_repo_dir, ckpt_path, device=device)
    return run_simpl_inference_with_model(
        model=model,
        av2_val_dir=av2_val_dir,
        cache_val_dir=cache_val_dir,
        alarm_val_dir=alarm_val_dir,
        out_dir=out_dir,
        eval_timesteps=eval_timesteps,
        map_mode=map_mode,
        batch_size=batch_size,
        device=device,
        limit_seqs=limit_seqs,
        num_workers=num_workers,
    )


def _city_to_gt_ego(city_xy: np.ndarray, ego_pose_fut: np.ndarray) -> np.ndarray:
    """Convert `(..., T, 2)` city coords to dynamic GT ego frame `(..., T, 2)`."""
    ex = ego_pose_fut[..., 0]
    ey = ego_pose_fut[..., 1]
    eh = ego_pose_fut[..., 2]
    cos_h = np.cos(eh)
    sin_h = np.sin(eh)
    dx = city_xy[..., 0] - ex
    dy = city_xy[..., 1] - ey
    return np.stack([cos_h * dx + sin_h * dy, -sin_h * dx + cos_h * dy], axis=-1)


def _compute_traj_metrics(err_dist: np.ndarray, fut_valid: np.ndarray) -> dict[str, float]:
    """Compute ADE/FDE at 1s/2s/3s and MissRate@2m for `(N, 30)` Euclidean error matrix."""
    out: dict[str, float] = {"n_vehicles": int((fut_valid.any(axis=1)).sum())}
    for sec, end_idx in (("1s", 10), ("2s", 20), ("3s", 30)):
        sub_v = fut_valid[:, :end_idx]
        has_any = sub_v.any(axis=1)
        if has_any.any():
            denom = np.maximum(sub_v[has_any].sum(axis=1), 1)
            ade = np.where(sub_v[has_any], err_dist[has_any, :end_idx], 0.0).sum(axis=1) / denom
            out[f"ade_{sec}"] = float(np.mean(ade))
        else:
            out[f"ade_{sec}"] = float("nan")
        v_end = fut_valid[:, end_idx - 1]
        if v_end.any():
            fde = err_dist[v_end, end_idx - 1]
            out[f"fde_{sec}"] = float(np.mean(fde))
            if sec == "3s":
                out["mr_2m_3s"] = float(np.mean(fde > 2.0))
        else:
            out[f"fde_{sec}"] = float("nan")
            if sec == "3s":
                out["mr_2m_3s"] = float("nan")
    return out


def _score_simpl_alarms_at_tc(
    past_xy: np.ndarray,
    fut_ego_k: np.ndarray,
    probs_k: np.ndarray,
    rules_mod: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(top1_alarm, k6_prob_weighted)` for `(N, 6, 30, 2)` ego-frame SIMPL trajectories."""
    n = len(past_xy)
    top1_alarm = np.zeros(n, dtype=np.int8)
    prob_weighted = np.zeros(n, dtype=np.float64)
    top1_idx = np.argmax(probs_k, axis=1)
    alarm_fn = rules_mod.alarm_from_prediction

    past_clean = np.asarray(past_xy, dtype=np.float64).copy()
    past_valid = np.isfinite(past_clean).all(axis=-1)
    past_clean[~bev_obs_mask(past_clean, past_valid)] = np.nan

    for k in range(fut_ego_k.shape[1]):
        fk = np.asarray(fut_ego_k[:, k], dtype=np.float64)
        cand = rule_candidates(past_clean, fk, rules_mod)
        for i in np.flatnonzero(cand):
            hit = int(alarm_fn(past_clean[i], fk[i]))
            if hit:
                prob_weighted[i] += float(probs_k[i, k])
                if k == int(top1_idx[i]):
                    top1_alarm[i] = 1
    return top1_alarm, np.clip(prob_weighted, 0.0, 1.0)


def _eval_tc49_alarm_row(
    model_name: str,
    alarm: np.ndarray,
    score: np.ndarray | None,
    y_true: np.ndarray,
    is_hn: np.ndarray,
    is_curve: np.ndarray,
    *,
    is_valid_row: np.ndarray,
) -> dict[str, Any]:
    """Evaluate binary alarms (and optional continuous score) on the exact `tc=49` slice."""
    m = is_valid_row
    a = (alarm[m] > 0)
    y = (y_true[m] > 0)
    hn = is_hn[m]
    cv = is_curve[m]

    tp = int((a & y).sum())
    fp = int((a & ~y).sum())
    fn = int((~a & y).sum())
    n_pos = int(y.sum())
    recall = (tp / n_pos) if n_pos > 0 else float("nan")
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    f1 = (2.0 * recall * prec / (recall + prec)) if (np.isfinite(recall) and np.isfinite(prec) and (recall + prec) > 0) else 0.0

    rec: dict[str, Any] = {
        "model": model_name,
        "n_windows": int(m.sum()),
        "n_pos_tc49": n_pos,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": recall,
        "precision": prec,
        "f1": f1,
        "fp_straight": int((a & ~y & ~cv).sum()),
        "fp_curve": int((a & ~y & cv).sum()),
        "hard_neg_fp": int((a & hn).sum()),
        "pr_auc": float("nan"),
        "roc_auc": float("nan"),
    }
    if score is not None:
        s = score[m]
        if np.isfinite(s).all() and np.unique(y).size == 2:
            rec["pr_auc"] = float(average_precision_score(y.astype(np.int32), s))
            rec["roc_auc"] = float(roc_auc_score(y.astype(np.int32), s))
    return rec


def evaluate_simpl_benchmark(
    hdmap_npz: Path,
    nomap_npz: Path,
    latency_json: Path,
    cache_val_dir: Path,
    alarm_val_dir: Path,
    labels_val_csv: Path,
    hardneg_val_csv: Path | None,
    exclude_val_csvs: list[Path],
    sehyun_dir: Path,
    baseline_alarms: dict[str, pd.DataFrame],
    prob_models: dict[str, tuple[pd.DataFrame, float]],
    tables_dir: Path,
    figures_dir: Path,
    *,
    e2_seeds: Sequence[int] = (0, 1, 2),
    tsum_system_bench: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Generate Axes 1, 2, 3 comparison tables and `opensource_comparison.png` with AV2 attribution."""
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    hd = np.load(hdmap_npz)
    nm = np.load(nomap_npz)
    lat_data = json.loads(Path(latency_json).read_text(encoding="utf-8"))

    rows = hd["row"].astype(np.int64)
    tcs = hd["tc"].astype(np.int64)
    slots = hd["slot"].astype(np.int64)
    tc49_sel = tcs == 49
    rows, tcs, slots = rows[tc49_sel], tcs[tc49_sel], slots[tc49_sel]
    n_win = len(rows)

    rel_xy = np.load(cache_val_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(cache_val_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(cache_val_dir / "agent_meta.npy", mmap_mode="r")
    ego_pose = np.load(cache_val_dir / "ego_pose.npy", mmap_mode="r")
    seq_df = pd.read_parquet(cache_val_dir / "seq_ids.parquet")
    trk_df = pd.read_parquet(cache_val_dir / "track_ids.parquet")

    seq_lut = {int(r): normalize_id(s) for r, s in zip(seq_df["row"], seq_df["seq_id"])}
    trk_lut = {(int(r), int(s)): normalize_id(t) for r, s, t in zip(trk_df["row"], trk_df["slot"], trk_df["track_id"])}

    # Curve sequence classification matching `operating_point.py`
    heading = np.unwrap(np.asarray(ego_pose[:, :, 2], dtype=np.float64), axis=1)
    if heading.shape[1] <= CURVE_STEPS:
        turn_deg = np.degrees(np.abs(heading[:, -1] - heading[:, 0]))
    else:
        turn_deg = np.degrees(np.abs(heading[:, CURVE_STEPS:] - heading[:, :-CURVE_STEPS]).max(axis=1))
    is_curve_seq = turn_deg >= CURVE_DEG
    is_curve_win = is_curve_seq[rows]

    # ROI mask & GT future in ego frame
    x_tc = rel_xy[rows, slots, tcs, 0]
    y_tc = rel_xy[rows, slots, tcs, 1]
    in_roi = roi_mask(x_tc, y_tc, valid[rows, slots, tcs], x_min=ROI_X_MIN, x_max=ROI_X_MAX, y_abs=ROI_Y_ABS)

    fut_steps = tcs[:, None] + 1 + np.arange(PRED_STEPS)
    n_steps = rel_xy.shape[2]
    in_bounds = fut_steps < n_steps
    fut_clamped = np.minimum(fut_steps, n_steps - 1)
    gt_fut_ego = np.asarray(rel_xy[rows[:, None], slots[:, None], fut_clamped], dtype=np.float64)
    gt_fut_valid = in_bounds & np.asarray(valid[rows[:, None], slots[:, None], fut_clamped], dtype=bool)
    ego_fut_pose = np.asarray(ego_pose[rows[:, None], fut_clamped], dtype=np.float64)  # (N, 30, 3)

    # Align with alarm_val index for CV and E2 predictions
    raw_idx = np.load(alarm_val_dir / "index.npy", mmap_mode="r")
    r_all = np.asarray(raw_idx[:, 0], dtype=np.int64)
    t0_all = np.asarray(raw_idx[:, 1], dtype=np.int64)
    s_all = np.asarray(raw_idx[:, 2], dtype=np.int64)
    non_frag = agent_meta[r_all, s_all, 1] != 0
    sel_alarm_idx = np.flatnonzero(non_frag & ((t0_all + (OBS_STEPS - 1)) == 49))
    # Map (row, slot) -> alarm_val index (handles --limit-seqs subset cleanly)
    rs_to_aidx = {(int(r_all[i]), int(s_all[i])): int(i) for i in sel_alarm_idx}
    aidx_for_win = np.array([rs_to_aidx[(int(r), int(s))] for r, s in zip(rows, slots)], dtype=np.int64)

    # --- Axis 1: 3s Trajectory Accuracy (ROI & Full BEV, All / Straight / Curve) ---
    traj_rows: list[dict[str, Any]] = []
    matched_both = hd["matched"][tc49_sel] & nm["matched"][tc49_sel]

    def _add_traj_eval(label: str, err_mat: np.ndarray, valid_mask: np.ndarray) -> None:
        for region_name, reg_mask in (("ROI (0-35m, |y|<=8m)", in_roi), ("BEV (0-50m, |y|<=15m)", np.ones(n_win, dtype=bool))):
            for split_name, sp_mask in (("all", np.ones(n_win, dtype=bool)), ("straight", ~is_curve_win), ("curve", is_curve_win)):
                m = matched_both & reg_mask & sp_mask
                met = _compute_traj_metrics(err_mat[m], valid_mask[m])
                traj_rows.append({"model": label, "region": region_name, "subset": split_name, **met})

    # CV baseline
    pred_cv_path = alarm_val_dir / "pred_cv.npy"
    if pred_cv_path.is_file():
        pred_cv = np.asarray(np.load(pred_cv_path, mmap_mode="r")[aidx_for_win], dtype=np.float64)
        _add_traj_eval("M2 (CV, 1s fit, No-Map)", np.linalg.norm(pred_cv - gt_fut_ego, axis=-1), gt_fut_valid)

    # E2 single-seed mean +/- std and 3-seed mean
    e2_preds: list[np.ndarray] = []
    for seed in e2_seeds:
        p_e2 = alarm_val_dir / f"pred_e2-p25-s{seed}.npy"
        if p_e2.is_file():
            e2_preds.append(np.asarray(np.load(p_e2, mmap_mode="r")[aidx_for_win], dtype=np.float64))
    if e2_preds:
        # 1-seed fair average across seeds
        for region_name, reg_mask in (("ROI (0-35m, |y|<=8m)", in_roi), ("BEV (0-50m, |y|<=15m)", np.ones(n_win, dtype=bool))):
            for split_name, sp_mask in (("all", np.ones(n_win, dtype=bool)), ("straight", ~is_curve_win), ("curve", is_curve_win)):
                m = matched_both & reg_mask & sp_mask
                per_seed = [_compute_traj_metrics(np.linalg.norm(p[m] - gt_fut_ego[m], axis=-1), gt_fut_valid[m]) for p in e2_preds]
                agg: dict[str, Any] = {
                    "model": "E2 (2s, No-Map, 1-seed mean)",
                    "region": region_name,
                    "subset": split_name,
                    "n_vehicles": per_seed[0]["n_vehicles"],
                }
                for mk in ("ade_1s", "fde_1s", "ade_2s", "fde_2s", "ade_3s", "fde_3s", "mr_2m_3s"):
                    vals = [d[mk] for d in per_seed if np.isfinite(d[mk])]
                    agg[mk] = float(np.mean(vals)) if vals else float("nan")
                traj_rows.append(agg)
        if len(e2_preds) > 1:
            e2_mean = np.mean(e2_preds, axis=0)
            _add_traj_eval("E2 (2s, No-Map, 3-seed mean)", np.linalg.norm(e2_mean - gt_fut_ego, axis=-1), gt_fut_valid)

    # SIMPL HD-Map ON and No-Map (Top-1 and min_6)
    simpl_gt_ego: dict[str, np.ndarray] = {}
    simpl_causal_ego: dict[str, np.ndarray] = {}
    simpl_probs: dict[str, np.ndarray] = {}
    for mode_key, display, npz_obj in (
        ("hdmap", "SIMPL (5s, HD-Map)", hd),
        ("nomap", "SIMPL (5s, No-Map)", nm),
    ):
        pc = npz_obj["pred_city"][tc49_sel].astype(np.float64)  # (N, 6, 30, 2)
        pr = npz_obj["pred_probs"][tc49_sel].astype(np.float64)  # (N, 6)
        av_pc = npz_obj["av_pred_city"][tc49_sel].astype(np.float64)  # (N, 30, 2)
        av_xy = npz_obj["av_tc_xy"][tc49_sel].astype(np.float64)
        av_h = npz_obj["av_tc_heading"][tc49_sel].astype(np.float64)

        # Project into GT ego frame (frame-invariant Euclidean distance = city-frame distance)
        ego_gt_k = _city_to_gt_ego(pc, ego_fut_pose[:, None, :, :])
        simpl_gt_ego[mode_key] = ego_gt_k
        simpl_probs[mode_key] = pr

        # Project into strictly causal predicted AV ego frame for Axis 2 alarm scoring
        ego_causal_k = np.full_like(ego_gt_k, np.nan)
        for i in range(n_win):
            if np.isfinite(av_pc[i]).all() and np.isfinite(pc[i]).all():
                ego_causal_k[i] = project_city_to_causal_av_ego_frame(pc[i], av_pc[i], av_xy[i], float(av_h[i]))
        simpl_causal_ego[mode_key] = ego_causal_k

        err_k = np.linalg.norm(ego_gt_k - gt_fut_ego[:, None, :, :], axis=-1)  # (N, 6, 30)
        top1_k = np.argmax(pr, axis=1)
        err_top1 = err_k[np.arange(n_win), top1_k]
        _add_traj_eval(f"{display} Top-1 (K=1)", err_top1, gt_fut_valid)

        # min_6 selects mode with minimum valid 3s FDE (fallback to last valid step)
        last_v_step = np.where(gt_fut_valid, np.arange(PRED_STEPS)[None, :], -1).max(axis=1)
        safe_last = np.maximum(last_v_step, 0)
        fde_per_k = err_k[np.arange(n_win)[:, None], np.arange(6)[None, :], safe_last[:, None]]
        best_k = np.nanargmin(np.where(np.isfinite(fde_per_k), fde_per_k, 1e9), axis=1)
        err_min6 = err_k[np.arange(n_win), best_k]
        _add_traj_eval(f"{display} min_6 (K=6)", err_min6, gt_fut_valid)

    traj_df = pd.DataFrame(traj_rows)
    _write_table_pair(traj_df, tables_dir / "opensource_traj_comparison", "Open-Source SOTA (SIMPL) vs E2 3s Trajectory Comparison (tc=49)")

    # --- Axis 2: tc=49 Cut-in Alarm Comparison (full alarm_val universe, un-gated + ROI) ---
    events, excluded, hn_map = _load_sehyun_ground_truth(labels_val_csv, exclude_val_csvs, hardneg_val_csv, sehyun_dir)
    seq_ids_win = np.array([seq_lut[int(r)] for r in rows], dtype=object)
    trk_ids_win = np.array([trk_lut[(int(r), int(s))] for r, s in zip(rows, slots)], dtype=object)

    is_valid_tc49 = np.array([(s, t) not in excluded for s, t in zip(seq_ids_win, trk_ids_win)], dtype=bool) & matched_both
    y_true = np.zeros(n_win, dtype=np.int8)
    is_hn = np.zeros(n_win, dtype=bool)
    for i in range(n_win):
        key = (str(seq_ids_win[i]), str(trk_ids_win[i]))
        if any(ts0 <= 49 <= tc_e for ts0, tc_e in events.get(key, ())):
            y_true[i] = 1
        elif hn_map:
            for item in hn_map.get(key, ()):
                t_cross_hn = int(item[0]) if isinstance(item, tuple) else int(item)
                if (t_cross_hn - LABEL_FRAMES) <= 49 <= t_cross_hn:
                    is_hn[i] = True
                    break

    past_steps = tcs[:, None] - (OBS_STEPS - 1) + np.arange(OBS_STEPS)
    past_xy = np.asarray(rel_xy[rows[:, None], slots[:, None], past_steps], dtype=np.float64)
    rules_mod = load_sehyun_modules(sehyun_dir)["rules"]

    alarm_rows: list[dict[str, Any]] = []
    key_df = pd.DataFrame({"seq_id": seq_ids_win.astype(str), "track_id": trk_ids_win.astype(str), "timestep": tcs})

    # Align external baseline binary alarms (M1, M2, M3, M3+ROI, Oracle)
    for b_name, b_df in baseline_alarms.items():
        b_norm = b_df[["seq_id", "track_id", "timestep", "alarm"]].copy()
        b_norm["seq_id"] = _normalize_series(b_norm["seq_id"]).astype(str)
        b_norm["track_id"] = _normalize_series(b_norm["track_id"]).astype(str)
        b_norm["timestep"] = pd.to_numeric(b_norm["timestep"], errors="raise").astype(np.int64)
        b_norm = b_norm[b_norm["timestep"] == 49]
        aligned = key_df.merge(b_norm, on=["seq_id", "track_id", "timestep"], how="left", sort=False)
        a_vec = aligned["alarm"].fillna(0).to_numpy(dtype=np.int8)
        alarm_rows.append(_eval_tc49_alarm_row(b_name, a_vec, None, y_true, is_hn, is_curve_win, is_valid_row=is_valid_tc49))

    # SIMPL HD-Map & No-Map (Causal AV-pred frame: Top-1+rule, +ROI, K=6 prob-weighted +ROI; plus GT-Ego Ref)
    for mode_key, disp in (("hdmap", "SIMPL (HD-Map)"), ("nomap", "SIMPL (No-Map)")):
        top1_a, k6_p = _score_simpl_alarms_at_tc(past_xy, simpl_causal_ego[mode_key], simpl_probs[mode_key], rules_mod)
        alarm_rows.append(_eval_tc49_alarm_row(f"{disp} Top-1 + Rule", top1_a, None, y_true, is_hn, is_curve_win, is_valid_row=is_valid_tc49))
        alarm_rows.append(_eval_tc49_alarm_row(f"{disp} Top-1 + Rule + ROI", (top1_a.astype(bool) & in_roi).astype(np.int8), None, y_true, is_hn, is_curve_win, is_valid_row=is_valid_tc49))
        alarm_rows.append(_eval_tc49_alarm_row(f"{disp} K=6 Prob-Rule (p>=0.5)", (k6_p >= 0.5).astype(np.int8), k6_p, y_true, is_hn, is_curve_win, is_valid_row=is_valid_tc49))
        alarm_rows.append(_eval_tc49_alarm_row(f"{disp} K=6 Prob-Rule + ROI (p>=0.5)", ((k6_p >= 0.5) & in_roi).astype(np.int8), np.where(in_roi, k6_p, 0.0), y_true, is_hn, is_curve_win, is_valid_row=is_valid_tc49))

        gt_a, _ = _score_simpl_alarms_at_tc(past_xy, simpl_gt_ego[mode_key], simpl_probs[mode_key], rules_mod)
        alarm_rows.append(_eval_tc49_alarm_row(f"{disp} Top-1 + Rule (GT-Ego Ref)", gt_a, None, y_true, is_hn, is_curve_win, is_valid_row=is_valid_tc49))

    # Probability models (M5, M6 v1, M5-v2, M6-v2)
    for p_name, (p_df, th) in prob_models.items():
        p_norm = p_df[["seq_id", "track_id", "timestep", "prob"]].copy()
        p_norm["seq_id"] = _normalize_series(p_norm["seq_id"]).astype(str)
        p_norm["track_id"] = _normalize_series(p_norm["track_id"]).astype(str)
        p_norm["timestep"] = pd.to_numeric(p_norm["timestep"], errors="raise").astype(np.int64)
        p_norm = p_norm[p_norm["timestep"] == 49]
        aligned = key_df.merge(p_norm, on=["seq_id", "track_id", "timestep"], how="left", sort=False)
        p_vec = aligned["prob"].fillna(0.0).to_numpy(dtype=np.float64)
        a_vec = (p_vec >= float(th)).astype(np.int8)
        alarm_rows.append(_eval_tc49_alarm_row(p_name, a_vec, p_vec, y_true, is_hn, is_curve_win, is_valid_row=is_valid_tc49))

    alarm_df = pd.DataFrame(alarm_rows)
    _write_table_pair(alarm_df, tables_dir / "opensource_alarm_tc49", "Cut-In Alarm Comparison at Standard AV2 Timestep tc=49")

    # --- Axis 3: System & Deployment Comparison (5 transparent rows) ---
    lbl_all = pd.read_csv(labels_val_csv, dtype={"seq_id": str, "track_id": str})
    lbl_cut = lbl_all[lbl_all["event_type"].astype(str).str.strip() == "cut_in"].copy()
    lbl_cut["t_cross_idx"] = pd.to_numeric(lbl_cut["t_cross_idx"], errors="coerce")
    lbl_main = lbl_cut[lbl_cut["t_cross_idx"] >= 44]
    n_main_all = max(len(lbl_main), 1)
    cov_2s = float((lbl_main["t_cross_idx"] >= 19).sum() / n_main_all)
    cov_5s = float((lbl_main["t_cross_idx"] >= 50).sum() / n_main_all)
    n_all_cut = max(len(lbl_cut), 1)
    cov_all_2s = float((lbl_cut["t_cross_idx"] >= 19).sum() / n_all_cut)
    cov_all_5s = float((lbl_cut["t_cross_idx"] >= 50).sum() / n_all_cut)

    simpl_params = int(lat_data.get("simpl_params", 0))
    hd_lat = lat_data.get("hdmap", {})
    nm_lat = lat_data.get("nomap", {})
    tb = tsum_system_bench or {}

    sys_rows = [
        {
            "model": "SIMPL (HD-Map, 1 ckpt)",
            "hd_map_required": "Yes",
            "min_obs_s": 5.0,
            "nn_params": simpl_params,
            "gbdt_models": 0,
            "gpu_ms_scene_b1": hd_lat.get("gpu_ms_per_scene_b1", float("nan")),
            "gpu_ms_scene_b32": hd_lat.get("gpu_ms_per_scene_b32", float("nan")),
            "e2e_ms_scene_b1": hd_lat.get("e2e_ms_per_scene_b1", float("nan")),
            "main_event_coverage_pct": round(100.0 * cov_5s, 2),
            "all_event_coverage_pct": round(100.0 * cov_all_5s, 2),
        },
        {
            "model": "SIMPL (No-Map, 1 ckpt)",
            "hd_map_required": "No (ablation)",
            "min_obs_s": 5.0,
            "nn_params": simpl_params,
            "gbdt_models": 0,
            "gpu_ms_scene_b1": nm_lat.get("gpu_ms_per_scene_b1", float("nan")),
            "gpu_ms_scene_b32": nm_lat.get("gpu_ms_per_scene_b32", float("nan")),
            "e2e_ms_scene_b1": nm_lat.get("e2e_ms_per_scene_b1", float("nan")),
            "main_event_coverage_pct": round(100.0 * cov_5s, 2),
            "all_event_coverage_pct": round(100.0 * cov_all_5s, 2),
        },
        {
            "model": "E2 (1-seed, No-Map)",
            "hd_map_required": "No",
            "min_obs_s": 2.0,
            "nn_params": int(tb.get("e2_1seed", {}).get("nn_params", 1_833_084)),
            "gbdt_models": 0,
            "gpu_ms_scene_b1": tb.get("e2_1seed", {}).get("gpu_ms_scene_b1", float("nan")),
            "gpu_ms_scene_b32": tb.get("e2_1seed", {}).get("gpu_ms_scene_b32", float("nan")),
            "e2e_ms_scene_b1": tb.get("e2_1seed", {}).get("e2e_ms_scene_b1", float("nan")),
            "main_event_coverage_pct": round(100.0 * cov_2s, 2),
            "all_event_coverage_pct": round(100.0 * cov_all_2s, 2),
        },
        {
            "model": "M5-v2 (Past-Only LGBM, CPU-only)",
            "hd_map_required": "No",
            "min_obs_s": 2.0,
            "nn_params": 0,
            "gbdt_models": 3,
            "gpu_ms_scene_b1": 0.0,
            "gpu_ms_scene_b32": 0.0,
            "e2e_ms_scene_b1": tb.get("m5_v2", {}).get("e2e_ms_scene_b1", float("nan")),
            "main_event_coverage_pct": round(100.0 * cov_2s, 2),
            "all_event_coverage_pct": round(100.0 * cov_all_2s, 2),
        },
        {
            "model": "M6-v2 (Deployed: 3xE2 + 9xM6-A + 3xLGBM)",
            "hd_map_required": "No",
            "min_obs_s": 2.0,
            "nn_params": int(tb.get("m6_v2", {}).get("nn_params", 3 * 1_833_084)),
            "gbdt_models": 3,
            "gpu_ms_scene_b1": tb.get("m6_v2", {}).get("gpu_ms_scene_b1", float("nan")),
            "gpu_ms_scene_b32": tb.get("m6_v2", {}).get("gpu_ms_scene_b32", float("nan")),
            "e2e_ms_scene_b1": tb.get("m6_v2", {}).get("e2e_ms_scene_b1", float("nan")),
            "main_event_coverage_pct": round(100.0 * cov_2s, 2),
            "all_event_coverage_pct": round(100.0 * cov_all_2s, 2),
        },
    ]
    sys_df = pd.DataFrame(sys_rows)
    _write_table_pair(sys_df, tables_dir / "opensource_system_comparison", "Open-Source SOTA vs T-SUM System & Deployment Comparison")

    # --- Comparison Figure (`opensource_comparison.png`) ---
    _use_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # Left panel: 3s FDE (ROI, Straight vs Curve)
    ax0 = axes[0]
    roi_sub = traj_df[(traj_df["region"] == "ROI (0-35m, |y|<=8m)") & (traj_df["subset"].isin(["straight", "curve"]))]
    if not roi_sub.empty:
        piv = roi_sub.pivot(index="model", columns="subset", values="fde_3s")
        x_p = np.arange(len(piv))
        w_bar = 0.36
        if "straight" in piv.columns:
            ax0.bar(x_p - w_bar / 2, piv["straight"].fillna(0.0).to_numpy(), width=w_bar, label="Straight", color="#2b5c8f")
        if "curve" in piv.columns:
            ax0.bar(x_p + w_bar / 2, piv["curve"].fillna(0.0).to_numpy(), width=w_bar, label="Curve", color="#d97706")
        ax0.set_xticks(x_p)
        ax0.set_xticklabels(piv.index.tolist(), rotation=22, ha="right", fontsize=8)
        ax0.set_ylabel("3s FDE (m, lower is better)")
        ax0.set_title("3s Trajectory Error (ROI, tc=49)")
        ax0.legend(fontsize=8)
        ax0.grid(axis="y", alpha=0.3)

    # Right panel: tc=49 Alarm Precision vs False Positives
    ax1 = axes[1]
    keep_alarm = alarm_df[~alarm_df["model"].str.contains("GT-Ego Ref", na=False)].copy()
    if not keep_alarm.empty:
        x_a = np.arange(len(keep_alarm))
        ax1.bar(x_a, keep_alarm["fp"].fillna(0).to_numpy(), color="#64748b", alpha=0.75, label="FP count")
        ax1.set_xticks(x_a)
        ax1.set_xticklabels(keep_alarm["model"].tolist(), rotation=28, ha="right", fontsize=7.5)
        ax1.set_ylabel("False Positives at tc=49")
        ax1.set_title("Cut-In Alarm FP & Precision at tc=49")
        ax1.grid(axis="y", alpha=0.3)
        ax1_r = ax1.twinx()
        ax1_r.plot(x_a, (100.0 * keep_alarm["precision"].fillna(0.0)).to_numpy(), color="#dc2626", marker="o", lw=1.8, label="Precision (%)")
        ax1_r.set_ylabel("Precision (%)", color="#dc2626")

    fig.text(0.01, 0.01, AV2_ATTRIBUTION, fontsize=8, color="#5c677d")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig_path = figures_dir / "opensource_comparison.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    return {
        "traj_csv": tables_dir / "opensource_traj_comparison.csv",
        "alarm_csv": tables_dir / "opensource_alarm_tc49.csv",
        "system_csv": tables_dir / "opensource_system_comparison.csv",
        "figure": fig_path,
    }
