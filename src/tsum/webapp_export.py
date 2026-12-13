"""Stratified scenario bundle exporter for the offline novice-driver training webapp (Track 5).

Reads one BEV cache shard (`rel_xy.npy`, `valid.npy`, `agent_meta.npy`, `ego_pose.npy`,
`seq_ids.parquet`, `track_ids.parquet`, `meta.json`) plus cut-in labels and hard negatives,
draws a seeded stratified sample (cut-in / hard-negative trap / curved non-cut-in), and writes
a static JSON bundle (format v2) with ego-frame 10 Hz trajectories, headings, ego poses,
ground-truth label windows, and per-frame model predictions.

Bundle v2 conventions (consumed by `webapp/app.js`):
- `label_window` / `t_cross` exist only for `cut_in`; negatives carry `t_event` (hard negatives).
- `ego.pose[i]` = ego [x, y, yaw] at local frame i in the ego frame of the decision frame.
- `agents[].xy[i]` is in the ego frame of frame i; `agents[].yaw[i]` is relative to that ego heading.
- A `null` prediction entry means the model produced no window for that frame (not "no alarm").
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from tsum.schema import (
    AV2_ATTRIBUTION,
    CURVE_DEG,
    CURVE_STEPS,
    HZ,
    KAPPA_ABS_MAX,
    LABEL_FRAMES,
    LANE_WIDTH,
    PRED_STEPS,
    ROI_X_MAX,
    ROI_X_MIN,
    T_CROSS_MAIN_MAX,
    T_CROSS_MAIN_MIN,
    WEBAPP_BUNDLE_REQUIRED_KEYS,
    roi_mask,
    validate_dataframe,
)

BUNDLE_VERSION = 2
SCENARIO_TYPES: tuple[str, ...] = ("cut_in", "hard_negative", "curve")
HARDNEG_REASON_ORDER: tuple[str, ...] = ("lane_encroachment", "crossing")
LABEL_REQUIRED: tuple[str, ...] = ("seq_id", "track_id", "event_type", "t_cross_idx")
HARDNEG_REQUIRED: tuple[str, ...] = ("seq_id", "track_id", "t_cross_idx", "reason", "x_at_cross")
CURVE_BEFORE_STEPS: int = 20  # curve strength measured over [t_ref - 2 s, t_ref + 3 s] = 5 s
LEAD_IN_STEPS: int = 50  # 5 s of playback before the decision frame
MIN_REVEAL_STEPS: int = 10  # at least 1 s of real follow-up (up to 20-30 steps when available)
VIEW_X: tuple[float, float] = (-20.0, 60.0)
VIEW_Y_ABS: float = 20.0
KAPPA_WINDOW: int = 5
KAPPA_MIN_SPEED: float = 1.5
HEADING_HALF_SPAN: int = 2
HEADING_MIN_MOVE_M: float = 0.4
SIMULATION_NOTE = "AV2 정답 관측 궤적 기반 시뮬레이션"
FRAGMENT_CATEGORY = 0
_INT_WITH_ZERO_DECIMALS = re.compile(r"^([+-]?\d+)\.0+$")


def normalize_id(value: Any) -> str:
    """Same rule as the PBL scorer (`common.normalize_id`): only "5.0" -> "5"; "005"/UUIDs untouched."""
    s = str(value).strip()
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    return m.group(1) if m else s


def _normalize_ids(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(seq_id=df["seq_id"].map(normalize_id), track_id=df["track_id"].map(normalize_id))


def filter_preds_by_seqs(df: pd.DataFrame, target_seqs: set[str]) -> pd.DataFrame:
    """Filter `df` to `target_seqs` via unique() so millions of rows are not string-mapped."""
    if not target_seqs or df.empty:
        return df.iloc[0:0]
    raw = [u for u in df["seq_id"].unique() if pd.notna(u) and normalize_id(u) in target_seqs]
    return df.loc[df["seq_id"].isin(raw)] if raw else df.iloc[0:0]


def _apply_platt_scalar(p: float, cal: dict[str, float]) -> float:
    """Strictly monotonic Platt scaling sigmoid(a * logit(clip(p, 1e-6, 1-1e-6)) + b) with a > 0."""
    a, b = float(cal["a"]), float(cal["b"])
    if not (math.isfinite(a) and math.isfinite(b) and a > 0.0):
        raise ValueError(f"Invalid Platt calibrator (requires finite a > 0, b): {cal!r}")
    pc = float(np.clip(float(p), 1e-6, 1.0 - 1e-6))
    z = a * math.log(pc / (1.0 - pc)) + b
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))


@dataclass(frozen=True)
class Shard:
    """Memory-mapped BEV cache shard with O(1) track lookups."""

    path: Path
    rel_xy: np.ndarray  # (S, A, T, 2) ego frame at each timestep, x forward / y left
    valid: np.ndarray  # (S, A, T)
    agent_meta: np.ndarray  # (S, A, 2) -> (type_idx, object_category)
    ego_pose: np.ndarray  # (S, T, 3) -> global x, y, heading
    seq_to_row: dict[str, int]
    slot_lookup: dict[tuple[int, str], int]
    row_slots: dict[int, list[tuple[int, str]]]
    type_names: list[str]

    @property
    def n_steps(self) -> int:
        return int(self.rel_xy.shape[2])

    def slot_of(self, row: int, track_id: str) -> int | None:
        return self.slot_lookup.get((int(row), str(track_id)))

    def track_ids_of(self, row: int) -> dict[int, str]:
        return dict(self.row_slots.get(int(row), []))


def load_shard(shard_path: Path) -> Shard:
    """Open a cache shard directory with memory-mapped arrays; index `track_ids.parquet` once."""
    shard_path = Path(shard_path)
    meta = json.loads((shard_path / "meta.json").read_text(encoding="utf-8"))
    seq_df = pd.read_parquet(shard_path / "seq_ids.parquet")
    tracks = pd.read_parquet(shard_path / "track_ids.parquet")
    rows = tracks["row"].to_numpy(np.int64)
    slots = tracks["slot"].to_numpy(np.int64)
    tids = [normalize_id(t) for t in tracks["track_id"].astype(str)]
    slot_lookup: dict[tuple[int, str], int] = {}
    row_slots: dict[int, list[tuple[int, str]]] = {}
    for r, s, t in zip(rows.tolist(), slots.tolist(), tids):
        slot_lookup[(r, t)] = s
        row_slots.setdefault(r, []).append((s, t))
    for lst in row_slots.values():
        lst.sort()
    return Shard(
        path=shard_path,
        rel_xy=np.load(shard_path / "rel_xy.npy", mmap_mode="r"),
        valid=np.load(shard_path / "valid.npy", mmap_mode="r"),
        agent_meta=np.load(shard_path / "agent_meta.npy", mmap_mode="r"),
        ego_pose=np.load(shard_path / "ego_pose.npy", mmap_mode="r"),
        seq_to_row={normalize_id(s): int(r) for r, s in zip(seq_df["row"], seq_df["seq_id"])},
        slot_lookup=slot_lookup,
        row_slots=row_slots,
        type_names=list(meta.get("type_names", [])),
    )


def max_yaw_change_5s(ego_pose: np.ndarray, window: int = CURVE_STEPS, chunk: int = 4096) -> np.ndarray:
    """Max absolute ego heading change (rad) over any `window`-step span, per sequence (row-chunked)."""
    n = ego_pose.shape[0]
    out = np.empty(n, dtype=np.float64)
    for lo in range(0, n, chunk):
        heading = np.unwrap(np.asarray(ego_pose[lo:lo + chunk, :, 2], dtype=np.float64), axis=-1)
        if heading.shape[-1] <= window:
            out[lo:lo + chunk] = np.abs(heading[..., -1] - heading[..., 0])
        else:
            out[lo:lo + chunk] = np.abs(heading[..., window:] - heading[..., :-window]).max(axis=-1)
    return out


def causal_ego_motion(ego_pose_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame ego speed (m/s) and causal curvature (1/m) using only frames <= t (kappa[0] = 0)."""
    pose = np.asarray(ego_pose_row, dtype=np.float64)
    n = pose.shape[0]
    step = np.zeros(n)
    dyaw = np.zeros(n)
    if n > 1:
        step[1:] = np.hypot(np.diff(pose[:, 0]), np.diff(pose[:, 1]))
        dyaw[1:] = np.angle(np.exp(1j * np.diff(pose[:, 2])))
        step[0] = step[1]  # display-only speed for the very first frame
    speed = step * HZ
    omega = dyaw * HZ
    kappa = np.zeros(n)
    for t in range(1, n):
        lo = max(1, t - KAPPA_WINDOW + 1)
        v = float(speed[lo:t + 1].mean())
        if v >= KAPPA_MIN_SPEED:
            kappa[t] = float(omega[lo:t + 1].mean()) / v
    return speed, np.clip(kappa, -KAPPA_ABS_MAX, KAPPA_ABS_MAX)


def _wrap(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _to_global(rel: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """(A, n, 2) per-frame ego-frame points + (n, 3) global ego poses -> (A, n, 2) global points."""
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    gx = pose[:, 0] + c * rel[..., 0] - s * rel[..., 1]
    gy = pose[:, 1] + s * rel[..., 0] + c * rel[..., 1]
    return np.stack([gx, gy], axis=-1)


def _agent_headings(gxy: np.ndarray, val: np.ndarray, ego_heading: np.ndarray) -> np.ndarray:
    """Heading of each agent relative to the per-frame ego heading (NaN when never seen moving)."""
    n_agents, n = val.shape
    out = np.full((n_agents, n), np.nan)
    k = HEADING_HALF_SPAN
    for a in range(n_agents):
        g = np.full(n, np.nan)
        for i in range(n):
            if not val[a, i]:
                continue
            lo, hi = max(0, i - k), min(n - 1, i + k)
            while lo < i and not val[a, lo]:
                lo += 1
            while hi > i and not val[a, hi]:
                hi -= 1
            d = gxy[a, hi] - gxy[a, lo]
            if math.hypot(d[0], d[1]) >= HEADING_MIN_MOVE_M:
                g[i] = math.atan2(d[1], d[0])
        known = np.flatnonzero(np.isfinite(g))
        if known.size == 0:
            continue
        idx = np.maximum.accumulate(np.where(np.isfinite(g), np.arange(n), -1))
        idx[idx < 0] = known[0]
        filled = g[idx]
        filled[~val[a]] = np.nan
        out[a] = _wrap(filled - ego_heading)
    return out


def _ego_pose_in_ref(pose: np.ndarray, ref: int) -> np.ndarray:
    x0, y0, h0 = pose[ref]
    dx, dy = pose[:, 0] - x0, pose[:, 1] - y0
    c, s = math.cos(h0), math.sin(h0)
    return np.stack([c * dx + s * dy, -s * dx + c * dy, _wrap(pose[:, 2] - h0)], axis=-1)


def _num(v: Any, ndigits: int) -> float | None:
    f = float(v)
    return round(f, ndigits) if math.isfinite(f) else None


def _load_csv(path: Path, required: tuple[str, ...], name: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(df, required, name)
    df = _normalize_ids(df)
    df["t_cross_idx"] = pd.to_numeric(df["t_cross_idx"], errors="coerce")
    return df.dropna(subset=["t_cross_idx"]).assign(t_cross_idx=lambda d: d["t_cross_idx"].astype(int))


def _ref_ok(t: int, n_steps: int) -> bool:
    return T_CROSS_MAIN_MIN <= t <= min(T_CROSS_MAIN_MAX, n_steps - 1 - MIN_REVEAL_STEPS)


class PredIndex:
    """Per-(seq_id, track_id) sorted prediction arrays for the sequences of interest."""

    def __init__(self, model_preds: dict[str, pd.DataFrame], seq_filter: set[str], n_steps: int):
        self.models = sorted(model_preds)
        self.cols: dict[str, set[str]] = {}
        self.data: dict[str, dict[tuple[str, str], dict[str, np.ndarray]]] = {}
        for name in self.models:
            df = model_preds[name]
            validate_dataframe(df, ("seq_id", "track_id", "timestep"), f"model_preds[{name}]")
            cols = {c for c in ("alarm", "prob") if c in df.columns}
            if not cols:
                raise ValueError(f"model_preds[{name}] needs an 'alarm' or 'prob' column")
            self.cols[name] = cols
            df = filter_preds_by_seqs(df, seq_filter)[["seq_id", "track_id", "timestep", *sorted(cols)]]
            df = _normalize_ids(df)
            ts = pd.to_numeric(df["timestep"], errors="coerce")
            if ts.isna().any() or (ts % 1 != 0).any() or ((ts < 0) | (ts >= n_steps)).any():
                raise ValueError(f"model_preds[{name}]: timestep must be integers in [0, {n_steps - 1}]")
            df = df.assign(timestep=ts.astype(np.int64))
            if df.duplicated(["seq_id", "track_id", "timestep"]).any():
                raise ValueError(f"model_preds[{name}]: duplicate (seq_id, track_id, timestep) rows")
            if "alarm" in cols:
                a = pd.to_numeric(df["alarm"], errors="coerce")
                if not a.dropna().isin([0, 1]).all():
                    raise ValueError(f"model_preds[{name}]: alarm must be 0/1")
                df = df.assign(alarm=a)
            if "prob" in cols:
                df = df.assign(prob=pd.to_numeric(df["prob"], errors="coerce"))
            groups: dict[tuple[str, str], dict[str, np.ndarray]] = {}
            for key, grp in df.sort_values(["seq_id", "track_id", "timestep"]).groupby(["seq_id", "track_id"], sort=False):
                groups[key] = {c: grp[c].to_numpy() for c in ("timestep", *sorted(cols))}
            self.data[name] = groups

    def series(
        self, name: str, key: tuple[str, str], col: str, t0: int, n: int,
        cal: dict[str, float] | None = None,
    ) -> list[Any] | None:
        if col not in self.cols[name]:
            return None
        out: list[Any] = [None] * n
        grp = self.data[name].get(key)
        if grp is None:
            return out
        for t, v in zip(grp["timestep"].tolist(), grp[col].tolist()):
            i = t - t0
            if 0 <= i < n and v is not None and math.isfinite(float(v)):
                if col == "alarm":
                    out[i] = int(v)
                elif cal is not None:
                    out[i] = round(_apply_platt_scalar(float(v), cal), 6)
                else:
                    out[i] = round(float(v), 4)
        return out

    def covers(self, key: tuple[str, str], lo: int, hi: int) -> bool:
        """Every model has at least one finite prediction for `key` within frames [lo, hi]."""
        for name in self.models:
            grp = self.data[name].get(key)
            if grp is None:
                return False
            ts = grp["timestep"]
            sel = (ts >= lo) & (ts <= hi)
            vals = np.concatenate([np.asarray(grp[c][sel], dtype=np.float64) for c in self.cols[name]])
            if not np.isfinite(vals).any():
                return False
        return True


def _event_candidates(shard: Shard, df: pd.DataFrame, kind: str, blocked_seqs: set[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in df.sort_values(["seq_id", "track_id", "t_cross_idx"]).itertuples(index=False):
        if rec.seq_id in blocked_seqs:
            continue
        row = shard.seq_to_row.get(rec.seq_id)
        t_ref = int(rec.t_cross_idx)
        if row is None or not _ref_ok(t_ref, shard.n_steps):
            continue
        slot = shard.slot_of(row, rec.track_id)
        if slot is None or not bool(shard.valid[row, slot, t_ref]):
            continue
        if int(shard.agent_meta[row, slot, 1]) == FRAGMENT_CATEGORY:
            continue  # track fragments carry no PBL alarm windows and are excluded from scoring
        cand = {"type": kind, "seq_id": rec.seq_id, "track_id": rec.track_id, "row": row, "slot": slot,
                "t_ref": t_ref}
        if kind == "cut_in":
            cand.update(subtype="cut_in", t_cross=t_ref)
        else:
            cand.update(subtype=str(rec.reason), t_event=t_ref)
        out.append(cand)
    return out


def _curve_target(shard: Shard, row: int, t_ref: int, blocked: set[str]) -> tuple[int, str] | None:
    """Adjacent-lane, non-fragment actor in the ROI at `t_ref` closest to the neighbour lane centre."""
    best: tuple[float, int, str] | None = None
    xy = np.asarray(shard.rel_xy[row, :, t_ref, :], dtype=np.float64)
    ok = roi_mask(xy[:, 0], xy[:, 1], np.asarray(shard.valid[row, :, t_ref]))
    cats = np.asarray(shard.agent_meta[row, :, 1])
    for slot, track_id in shard.row_slots.get(row, []):
        if not ok[slot] or int(cats[slot]) == FRAGMENT_CATEGORY or track_id in blocked:
            continue
        abs_y = abs(float(xy[slot, 1]))
        if abs_y <= LANE_WIDTH / 2:
            continue
        score = abs(abs_y - LANE_WIDTH)
        if best is None or (score, slot) < (best[0], best[1]):
            best = (score, slot, track_id)
    return None if best is None else (best[1], best[2])


def _curve_ref(heading_row: np.ndarray, n_steps: int) -> tuple[int, float] | None:
    """Decision frame inside the curve: maximise |yaw change| over [t - 2 s, t + 3 s]."""
    h = np.unwrap(np.asarray(heading_row, dtype=np.float64))
    lo, hi = max(T_CROSS_MAIN_MIN, LEAD_IN_STEPS), min(T_CROSS_MAIN_MAX, n_steps - 1 - MIN_REVEAL_STEPS)
    if hi < lo:
        return None
    ts = np.arange(lo, hi + 1)
    change = np.abs(h[np.minimum(ts + PRED_STEPS, n_steps - 1)] - h[ts - CURVE_BEFORE_STEPS])
    k = int(np.argmax(change))
    if change[k] < math.radians(CURVE_DEG):
        return None
    return int(ts[k]), math.degrees(float(change[k]))


def _curve_candidates(
    shard: Shard, curved_rows: list[int], blocked_seqs: set[str], hardneg: pd.DataFrame,
    preds: PredIndex | None, require_preds: bool, rng: np.random.Generator, n_need: int,
) -> list[dict[str, Any]]:
    if n_need <= 0:
        return []
    row_to_seq = {r: s for s, r in shard.seq_to_row.items()}
    blocked_tracks: dict[str, set[str]] = {}
    for rec in hardneg.itertuples(index=False):
        blocked_tracks.setdefault(rec.seq_id, set()).add(rec.track_id)
    rows = [r for r in curved_rows if row_to_seq.get(r) not in blocked_seqs]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    out: list[dict[str, Any]] = []
    for row in rows:
        seq_id = row_to_seq[row]
        ref = _curve_ref(shard.ego_pose[row, :, 2], shard.n_steps)
        if ref is None:
            continue
        t_ref, yaw_deg = ref
        hit = _curve_target(shard, row, t_ref, blocked_tracks.get(seq_id, set()))
        if hit is None:
            continue
        slot, track_id = hit
        if require_preds and preds is not None and not preds.covers((seq_id, track_id), t_ref - LABEL_FRAMES, t_ref):
            continue
        out.append({"type": "curve", "subtype": "curve_non_cutin", "seq_id": seq_id, "track_id": track_id,
                    "row": row, "slot": slot, "t_ref": t_ref, "yaw_deg": round(yaw_deg, 2)})
        if len(out) >= n_need:
            break
    return out


def _sample(cands: list[dict[str, Any]], n: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    if n <= 0 or not cands:
        return []
    idx = np.sort(rng.choice(len(cands), size=min(n, len(cands)), replace=False))
    return [cands[int(i)] for i in idx]


def _sample_hardneg(cands: list[dict[str, Any]], n: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Split the hard-negative quota evenly across reasons (lane touches first), filling shortfalls."""
    reasons = [r for r in HARDNEG_REASON_ORDER if any(c["subtype"] == r for c in cands)]
    reasons += sorted({c["subtype"] for c in cands} - set(reasons))
    if n <= 0 or not reasons:
        return []
    pools = {r: [c for c in cands if c["subtype"] == r] for r in reasons}
    quota = {r: n // len(reasons) + (1 if i < n % len(reasons) else 0) for i, r in enumerate(reasons)}
    spare = sum(max(0, quota[r] - len(pools[r])) for r in reasons)
    for r in reasons:  # hand unused quota to reasons that still have candidates, in priority order
        extra = min(spare, max(0, len(pools[r]) - quota[r]))
        quota[r] += extra
        spare -= extra
    picked: list[dict[str, Any]] = []
    for r in reasons:
        picked += _sample(pools[r], quota[r], rng)
    return picked


def _scenario_payload(
    shard: Shard, cand: dict[str, Any], preds: PredIndex,
    platt_calibrators: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    row, t_ref = cand["row"], cand["t_ref"]
    t0 = max(0, t_ref - LEAD_IN_STEPS)
    t_end = min(shard.n_steps - 1, t_ref + PRED_STEPS)
    n = t_end - t0 + 1
    pose_full = np.asarray(shard.ego_pose[row], dtype=np.float64)
    speed, kappa = causal_ego_motion(pose_full)
    pose = pose_full[t0:t_end + 1]
    rel = np.asarray(shard.rel_xy[row, :, t0:t_end + 1, :], dtype=np.float64)
    val = np.asarray(shard.valid[row, :, t0:t_end + 1], dtype=bool) & np.isfinite(rel).all(axis=-1)
    in_view = val & (rel[..., 0] >= VIEW_X[0]) & (rel[..., 0] <= VIEW_X[1]) & (np.abs(rel[..., 1]) <= VIEW_Y_ABS)
    yaw = _agent_headings(_to_global(rel, pose), val, pose[:, 2])
    meta = np.asarray(shard.agent_meta[row])
    agents = []
    for slot, track_id in shard.row_slots.get(row, []):
        is_target = slot == cand["slot"]
        if not is_target and not in_view[slot].any():
            continue
        type_idx, category = int(meta[slot, 0]), int(meta[slot, 1])
        type_name = shard.type_names[type_idx] if 0 <= type_idx < len(shard.type_names) else "unknown"
        xy = [[_num(rel[slot, i, 0], 2), _num(rel[slot, i, 1], 2)] if val[slot, i] else None for i in range(n)]
        agents.append({"track_id": track_id, "type": type_name, "category": category, "is_target": is_target,
                       "xy": xy, "yaw": [_num(v, 3) if np.isfinite(v) else None for v in yaw[slot]]})
    agents.sort(key=lambda a: (not a["is_target"], a["track_id"]))

    key = (cand["seq_id"], cand["track_id"])
    cals = platt_calibrators or {}
    predictions = {name: {"alarm": preds.series(name, key, "alarm", t0, n),
                          "prob": preds.series(name, key, "prob", t0, n, cal=cals.get(name))}
                   for name in preds.models}

    is_cut = cand["type"] == "cut_in"
    payload: dict[str, Any] = {
        "id": f"{cand['type']}:{cand['seq_id']}:{cand['track_id']}:{t_ref}",
        "type": cand["type"],
        "subtype": cand["subtype"],
        "seq_id": cand["seq_id"],
        "track_id": cand["track_id"],
        "t0": t0,
        "t_ref": t_ref,
        "n_frames": n,
        "decision_frame": t_ref - t0,
        "t_cross": t_ref if is_cut else None,
        "label_window": [max(0, t_ref - LABEL_FRAMES), t_ref] if is_cut else None,
        "ego": {
            "speed": [_num(v, 2) for v in speed[t0:t_end + 1]],
            "kappa": [_num(v, 5) for v in kappa[t0:t_end + 1]],
            "pose": [[_num(p[0], 2), _num(p[1], 2), _num(p[2], 4)] for p in _ego_pose_in_ref(pose, t_ref - t0)],
        },
        "agents": agents,
        "predictions": predictions,
    }
    if cand["type"] == "hard_negative":
        payload["t_event"] = cand["t_event"]
    if cand["type"] == "curve":
        payload["max_yaw_change_deg_5s"] = cand["yaw_deg"]
    return payload


def export_webapp_bundle(
    shard_path: Path,
    labels_csv: Path,
    hardneg_csv: Path,
    model_preds: dict[str, pd.DataFrame],
    out_json: Path,
    n_cutin: int = 15,
    n_hardneg: int = 15,
    n_curve: int = 10,
    seed: int = 42,
    require_preds: bool = True,
    model_info: dict[str, dict[str, Any]] | None = None,
    platt_calibrators: dict[str, dict[str, float]] | None = None,
) -> Path:
    """Write a seeded, stratified 10 Hz scenario bundle (`meta`, `scenarios`) for the webapp.

    Strata: labelled `cut_in` events and hard negatives with the decision frame in the main window
    (and >= 1 s of follow-up), plus curved non-cut-in scenes (>= 5 deg ego yaw change around the
    decision frame). Negatives never come from sequences that contain any labelled cut-in/ambiguous
    event; track fragments are skipped; hard negatives must cross inside the ROI (0-35 m ahead) and
    are split evenly across reasons. With `require_preds` and model tables given, every model must
    have predictions for the target in the 2.5 s before the decision frame. When a stratum has fewer
    candidates than requested, every available candidate is kept with its type tag.
    """
    for name, df in model_preds.items():
        validate_dataframe(df, ("seq_id", "track_id", "timestep"), f"model_preds[{name}]")
        if not ({"alarm", "prob"} & set(df.columns)):
            raise ValueError(f"model_preds[{name}] needs an 'alarm' or 'prob' column")
    for cal in (platt_calibrators or {}).values():
        _apply_platt_scalar(0.5, cal)

    shard = load_shard(Path(shard_path))
    labels_all = _load_csv(Path(labels_csv), LABEL_REQUIRED, "labels_csv")
    labels = labels_all[labels_all["event_type"] == "cut_in"]
    hardneg = _load_csv(Path(hardneg_csv), HARDNEG_REQUIRED, "hardneg_csv")
    hardneg = hardneg[pd.to_numeric(hardneg["x_at_cross"], errors="coerce").between(ROI_X_MIN, ROI_X_MAX)]
    event_seqs = set(labels_all["seq_id"])

    yaw = max_yaw_change_5s(shard.ego_pose)
    row_to_seq = {r: s for s, r in shard.seq_to_row.items()}
    curved_rows = [int(r) for r in np.flatnonzero(yaw >= math.radians(CURVE_DEG)) if int(r) in row_to_seq]

    cut_cands = _event_candidates(shard, labels, "cut_in", set())
    hn_cands = _event_candidates(shard, hardneg, "hard_negative", event_seqs)
    need_preds = require_preds and bool(model_preds)
    if need_preds:
        common_seqs = set.intersection(*(
            {normalize_id(u) for u in df["seq_id"].unique() if pd.notna(u)}
            for df in model_preds.values()
        ))
        cut_cands = [c for c in cut_cands if c["seq_id"] in common_seqs]
        hn_cands = [c for c in hn_cands if c["seq_id"] in common_seqs]
        curved_rows = [r for r in curved_rows if row_to_seq[r] in common_seqs]

    rng = np.random.default_rng(seed)
    chosen = (
        _sample(cut_cands, n_cutin, rng)
        + _sample_hardneg(hn_cands, n_hardneg, rng)
        + _curve_candidates(shard, curved_rows, event_seqs, hardneg, None, False, rng, n_curve)
    )
    preds = PredIndex(model_preds, {c["seq_id"] for c in chosen}, shard.n_steps)
    if need_preds:
        def covered(c: dict[str, Any], p: PredIndex) -> bool:
            return p.covers((c["seq_id"], c["track_id"]), c["t_ref"] - LABEL_FRAMES, c["t_ref"])

        uncovered = [c for c in chosen if not covered(c, preds)]
        if uncovered:  # rare fallback: seq_id existed in preds, but target track missed [t_ref-25, t_ref]
            cand_seqs = {c["seq_id"] for c in cut_cands} | {c["seq_id"] for c in hn_cands} | {
                row_to_seq[r] for r in curved_rows
            }
            preds = PredIndex(model_preds, cand_seqs, shard.n_steps)
            cut_cands = [c for c in cut_cands if covered(c, preds)]
            hn_cands = [c for c in hn_cands if covered(c, preds)]
            rng = np.random.default_rng(seed)
            chosen = (
                _sample(cut_cands, n_cutin, rng)
                + _sample_hardneg(hn_cands, n_hardneg, rng)
                + _curve_candidates(shard, curved_rows, event_seqs, hardneg, preds, True, rng, n_curve)
            )
    scenarios = [_scenario_payload(shard, cand, preds, platt_calibrators) for cand in chosen]
    actual = {kind: sum(sc["type"] == kind for sc in scenarios) for kind in SCENARIO_TYPES}

    info = {}
    cals = platt_calibrators or {}
    for name in preds.models:
        cal = cals.get(name)
        given = dict((model_info or {}).get(name, {}))
        thr_scalar = given.get("threshold")
        thrs_raw = given.get("thresholds")
        entry: dict[str, Any] = {
            "kind": given.get("kind", "prob" if "prob" in preds.cols[name] else "alarm"),
            "threshold": (
                round(_apply_platt_scalar(float(thr_scalar), cal), 6)
                if thr_scalar is not None and cal is not None
                else thr_scalar
            ),
            "label": given.get("label", name),
        }
        if isinstance(thrs_raw, dict):
            thrs_out = {
                k: (
                    round(_apply_platt_scalar(float(v), cal), 6)
                    if v is not None and cal is not None
                    else (float(v) if v is not None else None)
                )
                for k, v in thrs_raw.items()
            }
            entry["thresholds"] = thrs_out
            if entry["threshold"] is None and thrs_out.get("high_recall") is not None:
                entry["threshold"] = thrs_out["high_recall"]
        info[name] = entry
    bundle = {
        "meta": {
            "version": BUNDLE_VERSION,
            "attribution": f"{AV2_ATTRIBUTION} | {SIMULATION_NOTE}",
            "source_shard": shard.path.name,
            "seed": int(seed),
            "hz": HZ,
            "label_frames": LABEL_FRAMES,
            "pred_steps": PRED_STEPS,
            "lane_width": LANE_WIDTH,
            "frame": "ego-relative per timestep: x forward (m), y left (m); ego.pose in the decision-frame ego frame",
            "models": preds.models,
            "models_info": info,
            "counts": {
                "requested": {"cut_in": int(n_cutin), "hard_negative": int(n_hardneg), "curve": int(n_curve)},
                "actual": actual,
                "eligible": {"cut_in": len(cut_cands), "hard_negative": len(hn_cands)},
            },
        },
        "scenarios": scenarios,
    }
    assert tuple(bundle) == WEBAPP_BUNDLE_REQUIRED_KEYS
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    out_json.write_text(text + "\n", encoding="utf-8")
    return out_json


def _read_table(path: str) -> pd.DataFrame:
    p = Path(path).expanduser()
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, dtype={"seq_id": str, "track_id": str})


def vote_alarm_tables(tables: list[pd.DataFrame], min_votes: int) -> pd.DataFrame:
    """Combine per-seed alarm tables on identical keys: alarm = 1 when >= `min_votes` seeds alarm."""
    key = ["seq_id", "track_id", "timestep"]
    base = _normalize_ids(tables[0][key + ["alarm"]])
    votes = base["alarm"].to_numpy(np.int64).copy()
    for other in tables[1:]:
        other = _normalize_ids(other[key + ["alarm"]])
        if not other[key].reset_index(drop=True).equals(base[key].reset_index(drop=True)):
            raise ValueError("vote tables must share identical (seq_id, track_id, timestep) rows in order")
        votes += other["alarm"].to_numpy(np.int64)
    return base[key].assign(alarm=(votes >= int(min_votes)).astype(np.int8))


def read_model_preds(specs: list[str], vote_specs: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Parse `NAME=path` (and `NAME=p1,p2,p3[@k]` majority-vote) CLI specs into prediction tables."""
    out: dict[str, pd.DataFrame] = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--pred expects NAME=PATH, got {spec!r}")
        out[name] = _read_table(path)
    for spec in vote_specs or []:
        name, sep, rest = spec.partition("=")
        paths, _, k = rest.partition("@")
        files = [p for p in paths.split(",") if p]
        if not sep or not name or len(files) < 2:
            raise ValueError(f"--vote expects NAME=p1,p2[,p3][@k], got {spec!r}")
        out[name] = vote_alarm_tables([_read_table(p) for p in files], int(k) if k else len(files) // 2 + 1)
    return out


def _kv(specs: list[str], flag: str) -> dict[str, str]:
    out = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not sep or not name:
            raise ValueError(f"{flag} expects NAME=VALUE, got {spec!r}")
        out[name] = value
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the T-SUM webapp scenario bundle.")
    parser.add_argument("--shard", type=Path, help="BEV cache shard directory (e.g. ~/pbl_data/cache/mf-a45ff522/val)")
    parser.add_argument("--labels", type=Path, help="cut-in labels CSV (seq_id, track_id, event_type, t_cross_idx)")
    parser.add_argument("--hardneg", type=Path, help="hard negatives CSV (HARDNEG_COLS)")
    parser.add_argument("--pred", action="append", default=[], metavar="NAME=PATH",
                        help="per-frame model predictions (repeatable), e.g. M1=alarm_rule_baseline.csv")
    parser.add_argument("--vote", action="append", default=[], metavar="NAME=P1,P2,P3[@K]",
                        help="majority-vote alarm tables, e.g. M3=s0.csv,s1.csv,s2.csv (default K = majority)")
    parser.add_argument("--threshold", action="append", default=[], metavar="NAME=T",
                        help="locked operating threshold for a prob model (webapp derives alarms when no alarm column)")
    parser.add_argument("--label", action="append", default=[], metavar="NAME=TEXT", help="display label per model")
    parser.add_argument("--out", type=Path, required=True, help="output bundle JSON path")
    parser.add_argument("--n-cutin", type=int, default=15)
    parser.add_argument("--n-hardneg", type=int, default=15)
    parser.add_argument("--n-curve", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-missing-preds", action="store_true",
                        help="keep scenarios whose target has no prediction for some model")
    parser.add_argument("--mock", type=Path, metavar="DIR",
                        help="build a synthetic mock workspace in DIR and export from it (UI development)")
    args = parser.parse_args(argv)

    info: dict[str, dict[str, Any]] = {}
    for name, value in _kv(args.threshold, "--threshold").items():
        info.setdefault(name, {})["threshold"] = float(value)
    for name, value in _kv(args.label, "--label").items():
        info.setdefault(name, {})["label"] = value
    common = dict(n_cutin=args.n_cutin, n_hardneg=args.n_hardneg, n_curve=args.n_curve, seed=args.seed,
                  require_preds=not args.allow_missing_preds, model_info=info)

    if args.mock is not None:
        from tsum.schema import make_mock_workspace

        ws = make_mock_workspace(args.mock, n_seqs=8)
        preds = _mock_model_preds(ws["cache_val"])
        out = export_webapp_bundle(ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"], preds,
                                   args.out, **common)
    else:
        if not (args.shard and args.labels and args.hardneg):
            parser.error("--shard, --labels and --hardneg are required unless --mock is given")
        out = export_webapp_bundle(args.shard.expanduser(), args.labels.expanduser(), args.hardneg.expanduser(),
                                   read_model_preds(args.pred, args.vote), args.out, **common)
    print(out)
    return 0


def _mock_model_preds(shard_path: Path) -> dict[str, pd.DataFrame]:
    """Synthetic M1/M3/M5/M6 tables for UI development only (never used for reported numbers)."""
    shard = load_shard(shard_path)
    rows: dict[str, list[tuple[Any, ...]]] = {"M1": [], "M3": [], "M5": [], "M6": []}
    for seq_id, row in sorted(shard.seq_to_row.items()):
        for slot, track_id in shard.row_slots.get(row, []):
            y = np.asarray(shard.rel_xy[row, slot, :, 1], dtype=np.float64)
            for t in range(20, shard.n_steps):
                v_lat = (abs(y[t - 5]) - abs(y[t])) * HZ / 5.0
                near = max(0.0, 1.0 - (abs(y[t]) - LANE_WIDTH / 2) / LANE_WIDTH)
                naive = float(np.clip(0.5 * near + 0.8 * max(v_lat, 0.0), 0.0, 1.0))
                stay = float(np.clip(1.0 - abs(y[min(t + 10, len(y) - 1)]) / LANE_WIDTH, 0.0, 1.0))
                m5 = round(0.6 * naive + 0.2 * stay, 4)
                m6 = round(0.3 * naive + 0.7 * stay * near, 4)
                rows["M1"].append((seq_id, track_id, t, int(naive >= 0.35)))
                rows["M3"].append((seq_id, track_id, t, int(naive >= 0.45)))
                rows["M5"].append((seq_id, track_id, t, m5, int(m5 >= 0.5)))
                rows["M6"].append((seq_id, track_id, t, m6, int(m6 >= 0.5)))
    alarm_cols = ["seq_id", "track_id", "timestep", "alarm"]
    prob_cols = ["seq_id", "track_id", "timestep", "prob", "alarm"]
    return {
        "M1": pd.DataFrame(rows["M1"], columns=alarm_cols),
        "M3": pd.DataFrame(rows["M3"], columns=alarm_cols),
        "M5": pd.DataFrame(rows["M5"], columns=prob_cols),
        "M6": pd.DataFrame(rows["M6"], columns=prob_cols),
    }


if __name__ == "__main__":
    raise SystemExit(main())
