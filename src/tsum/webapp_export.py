"""Stratified scenario bundle exporter for the offline novice-driver training webapp (Track 5).

Reads one BEV cache shard (`rel_xy.npy`, `valid.npy`, `agent_meta.npy`, `ego_pose.npy`,
`seq_ids.parquet`, `track_ids.parquet`, `meta.json`) plus cut-in labels and hard negatives,
draws a seeded stratified sample (cut-in / hard-negative trap / curved non-cut-in), and writes
a static JSON bundle with ego-frame 10 Hz trajectories, causal lane guides, ground-truth label
windows, and per-frame model predictions.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tsum.schema import (
    AV2_ATTRIBUTION,
    HARDNEG_COLS,
    HZ,
    LABEL_COLS,
    LABEL_FRAMES,
    LANE_WIDTH,
    PRED_STEPS,
    T_CROSS_MAIN_MAX,
    T_CROSS_MAIN_MIN,
    WEBAPP_BUNDLE_REQUIRED_KEYS,
    roi_mask,
    validate_dataframe,
)

BUNDLE_VERSION = 1
SCENARIO_TYPES: tuple[str, ...] = ("cut_in", "hard_negative", "curve")
CURVE_YAW_DEG: float = 5.0
CURVE_WINDOW_STEPS: int = int(round(5.0 * HZ))
LEAD_IN_STEPS: int = 50  # 5 s of playback before the decision frame
VIEW_X: tuple[float, float] = (-20.0, 60.0)
VIEW_Y_ABS: float = 20.0
KAPPA_WINDOW: int = 5
KAPPA_MIN_SPEED: float = 1.5
KAPPA_ABS_MAX: float = 0.05
SIMULATION_NOTE = "AV2 정답 관측 궤적 기반 시뮬레이션"
FRAGMENT_CATEGORY = 0


@dataclass(frozen=True)
class Shard:
    """Memory-mapped BEV cache shard."""

    path: Path
    rel_xy: np.ndarray  # (S, A, T, 2) ego frame at each timestep, x forward / y left
    valid: np.ndarray  # (S, A, T)
    agent_meta: np.ndarray  # (S, A, 2) -> (type_idx, object_category)
    ego_pose: np.ndarray  # (S, T, 3) -> global x, y, heading
    seq_to_row: dict[str, int]
    tracks: pd.DataFrame  # row, slot, track_id
    type_names: list[str]

    @property
    def n_steps(self) -> int:
        return int(self.rel_xy.shape[2])

    def slot_of(self, row: int, track_id: str) -> int | None:
        hit = self.tracks[(self.tracks["row"] == row) & (self.tracks["track_id"] == track_id)]
        return None if hit.empty else int(hit["slot"].iloc[0])

    def track_ids_of(self, row: int) -> dict[int, str]:
        sub = self.tracks[self.tracks["row"] == row]
        return dict(zip(sub["slot"].astype(int), sub["track_id"].astype(str)))


def load_shard(shard_path: Path) -> Shard:
    """Open a cache shard directory with memory-mapped arrays."""
    shard_path = Path(shard_path)
    meta = json.loads((shard_path / "meta.json").read_text(encoding="utf-8"))
    seq_df = pd.read_parquet(shard_path / "seq_ids.parquet")
    tracks = pd.read_parquet(shard_path / "track_ids.parquet")
    tracks = tracks.assign(
        row=tracks["row"].astype(np.int64),
        slot=tracks["slot"].astype(np.int64),
        track_id=tracks["track_id"].astype(str),
    )
    return Shard(
        path=shard_path,
        rel_xy=np.load(shard_path / "rel_xy.npy", mmap_mode="r"),
        valid=np.load(shard_path / "valid.npy", mmap_mode="r"),
        agent_meta=np.load(shard_path / "agent_meta.npy", mmap_mode="r"),
        ego_pose=np.load(shard_path / "ego_pose.npy", mmap_mode="r"),
        seq_to_row={str(s): int(r) for r, s in zip(seq_df["row"], seq_df["seq_id"])},
        tracks=tracks,
        type_names=list(meta.get("type_names", [])),
    )


def max_yaw_change_5s(ego_pose: np.ndarray, window: int = CURVE_WINDOW_STEPS) -> np.ndarray:
    """Max absolute ego heading change (rad) over any `window`-step span, per sequence."""
    heading = np.unwrap(np.asarray(ego_pose[..., 2], dtype=np.float64), axis=-1)
    if heading.shape[-1] <= window:
        return np.abs(heading[..., -1] - heading[..., 0])
    return np.abs(heading[..., window:] - heading[..., :-window]).max(axis=-1)


def causal_ego_motion(ego_pose_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame ego speed (m/s) and causal curvature (1/m) using only frames <= t."""
    pose = np.asarray(ego_pose_row, dtype=np.float64)
    n = pose.shape[0]
    step = np.zeros(n)
    dyaw = np.zeros(n)
    if n > 1:
        step[1:] = np.hypot(np.diff(pose[:, 0]), np.diff(pose[:, 1]))
        dyaw[1:] = np.angle(np.exp(1j * np.diff(pose[:, 2])))
        step[0], dyaw[0] = step[1], dyaw[1]
    speed = step * HZ
    omega = dyaw * HZ
    kappa = np.zeros(n)
    for t in range(n):
        lo = max(0, t - KAPPA_WINDOW + 1)
        v = float(speed[lo:t + 1].mean())
        if v >= KAPPA_MIN_SPEED:
            kappa[t] = float(omega[lo:t + 1].mean()) / v
    return speed, np.clip(kappa, -KAPPA_ABS_MAX, KAPPA_ABS_MAX)


def _round_list(values: np.ndarray, ndigits: int) -> list[float]:
    return [round(float(v), ndigits) for v in values]


def _load_csv(path: Path, required: tuple[str, ...], name: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(df, required, name)
    return df


def _main_window(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_numeric(df["t_cross_idx"], errors="coerce")
    return df[(t >= T_CROSS_MAIN_MIN) & (t <= T_CROSS_MAIN_MAX)]


def _event_candidates(shard: Shard, df: pd.DataFrame, kind: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in df.sort_values(["seq_id", "track_id"]).itertuples(index=False):
        row = shard.seq_to_row.get(str(rec.seq_id))
        if row is None:
            continue
        slot = shard.slot_of(row, str(rec.track_id))
        if slot is None:
            continue
        t_cross = int(rec.t_cross_idx)
        if t_cross >= shard.n_steps or not bool(shard.valid[row, slot, t_cross]):
            continue
        cand = {"type": kind, "seq_id": str(rec.seq_id), "track_id": str(rec.track_id),
                "row": row, "slot": slot, "t_ref": t_cross, "t_cross": t_cross}
        cand["subtype"] = str(getattr(rec, "reason", "cut_in")) if kind == "hard_negative" else "cut_in"
        out.append(cand)
    return out


def _curve_target(shard: Shard, row: int, t_ref: int, blocked: set[str]) -> tuple[int, str] | None:
    """Adjacent-lane, non-fragment actor in the ROI at `t_ref` closest to the neighbour lane centre."""
    best: tuple[float, int, str] | None = None
    xy = np.asarray(shard.rel_xy[row, :, t_ref, :], dtype=np.float64)
    ok = roi_mask(xy[:, 0], xy[:, 1], np.asarray(shard.valid[row, :, t_ref]))
    cats = np.asarray(shard.agent_meta[row, :, 1])
    for slot, track_id in sorted(shard.track_ids_of(row).items()):
        if not ok[slot] or int(cats[slot]) == FRAGMENT_CATEGORY or track_id in blocked:
            continue
        abs_y = abs(float(xy[slot, 1]))
        if abs_y <= LANE_WIDTH / 2:
            continue
        score = abs(abs_y - LANE_WIDTH)
        if best is None or (score, slot) < (best[0], best[1]):
            best = (score, slot, track_id)
    return None if best is None else (best[1], best[2])


def _curve_candidates(
    shard: Shard, labels: pd.DataFrame, hardneg: pd.DataFrame, rng: np.random.Generator, n_need: int,
) -> list[dict[str, Any]]:
    if n_need <= 0:
        return []
    yaw = max_yaw_change_5s(shard.ego_pose)
    curved_rows = np.flatnonzero(yaw >= math.radians(CURVE_YAW_DEG))
    cutin_seqs = set(labels["seq_id"].astype(str))
    row_to_seq = {r: s for s, r in shard.seq_to_row.items()}
    blocked_by_seq: dict[str, set[str]] = {}
    for rec in hardneg.itertuples(index=False):
        blocked_by_seq.setdefault(str(rec.seq_id), set()).add(str(rec.track_id))
    rows = [int(r) for r in curved_rows if row_to_seq.get(int(r)) not in cutin_seqs]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    t_ref = min(shard.n_steps - 1 - PRED_STEPS, T_CROSS_MAIN_MAX)
    out: list[dict[str, Any]] = []
    for row in rows:
        seq_id = row_to_seq[row]
        hit = _curve_target(shard, row, t_ref, blocked_by_seq.get(seq_id, set()))
        if hit is None:
            continue
        slot, track_id = hit
        out.append({"type": "curve", "subtype": "curve_non_cutin", "seq_id": seq_id, "track_id": track_id,
                    "row": row, "slot": slot, "t_ref": t_ref, "t_cross": None,
                    "yaw_deg": round(math.degrees(float(yaw[row])), 2)})
        if len(out) >= n_need:
            break
    return out


def _sample(cands: list[dict[str, Any]], n: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    if n <= 0 or not cands:
        return []
    idx = np.sort(rng.choice(len(cands), size=min(n, len(cands)), replace=False))
    return [cands[int(i)] for i in idx]


def _index_predictions(model_preds: dict[str, pd.DataFrame]) -> dict[str, dict[tuple[str, str], pd.DataFrame]]:
    indexed: dict[str, dict[tuple[str, str], pd.DataFrame]] = {}
    for name in sorted(model_preds):
        df = model_preds[name]
        validate_dataframe(df, ("seq_id", "track_id", "timestep"), f"model_preds[{name}]")
        if "alarm" not in df.columns and "prob" not in df.columns:
            raise ValueError(f"model_preds[{name}] needs an 'alarm' or 'prob' column")
        df = df.assign(seq_id=df["seq_id"].astype(str), track_id=df["track_id"].astype(str))
        indexed[name] = {key: grp for key, grp in df.groupby(["seq_id", "track_id"], sort=False)}
    return indexed


def _frame_series(grp: pd.DataFrame | None, col: str, t0: int, n: int, has_col: bool) -> list[Any] | None:
    if not has_col:
        return None
    out: list[Any] = [None] * n
    if grp is None:
        return out
    for t, v in zip(grp["timestep"].astype(int), grp[col]):
        i = t - t0
        if 0 <= i < n and pd.notna(v):
            out[i] = int(v) if col == "alarm" else round(float(v), 4)
    return out


def _scenario_payload(
    shard: Shard, cand: dict[str, Any], preds: dict[str, dict[tuple[str, str], pd.DataFrame]],
    model_cols: dict[str, set[str]],
) -> dict[str, Any]:
    row, t_ref = cand["row"], cand["t_ref"]
    t0 = max(0, t_ref - LEAD_IN_STEPS)
    t_end = min(shard.n_steps - 1, t_ref + PRED_STEPS)
    n = t_end - t0 + 1
    speed, kappa = causal_ego_motion(np.asarray(shard.ego_pose[row]))
    rel = np.asarray(shard.rel_xy[row, :, t0:t_end + 1, :], dtype=np.float64)
    val = np.asarray(shard.valid[row, :, t0:t_end + 1], dtype=bool)
    in_view = val & (rel[..., 0] >= VIEW_X[0]) & (rel[..., 0] <= VIEW_X[1]) & (np.abs(rel[..., 1]) <= VIEW_Y_ABS)
    meta = np.asarray(shard.agent_meta[row])
    agents = []
    for slot, track_id in sorted(shard.track_ids_of(row).items()):
        is_target = slot == cand["slot"]
        if not is_target and not in_view[slot].any():
            continue
        type_idx, category = int(meta[slot, 0]), int(meta[slot, 1])
        type_name = shard.type_names[type_idx] if 0 <= type_idx < len(shard.type_names) else "unknown"
        xy = [[round(float(rel[slot, i, 0]), 2), round(float(rel[slot, i, 1]), 2)] if val[slot, i] else None
              for i in range(n)]
        agents.append({"track_id": track_id, "type": type_name, "category": category,
                       "is_target": is_target, "xy": xy})
    agents.sort(key=lambda a: (not a["is_target"], a["track_id"]))

    predictions = {}
    for name, groups in preds.items():
        grp = groups.get((cand["seq_id"], cand["track_id"]))
        predictions[name] = {
            "alarm": _frame_series(grp, "alarm", t0, n, "alarm" in model_cols[name]),
            "prob": _frame_series(grp, "prob", t0, n, "prob" in model_cols[name]),
        }

    t_cross = cand["t_cross"]
    payload = {
        "id": f"{cand['seq_id']}:{cand['track_id']}",
        "type": cand["type"],
        "subtype": cand["subtype"],
        "seq_id": cand["seq_id"],
        "track_id": cand["track_id"],
        "t0": t0,
        "n_frames": n,
        "decision_frame": t_ref - t0,
        "t_cross": t_cross,
        "label_window": None if t_cross is None else [max(0, t_cross - LABEL_FRAMES), t_cross],
        "ego": {"speed": _round_list(speed[t0:t_end + 1], 2), "kappa": _round_list(kappa[t0:t_end + 1], 5)},
        "agents": agents,
        "predictions": predictions,
    }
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
) -> Path:
    """Write a seeded, stratified 10 Hz scenario bundle (`meta`, `scenarios`) for the webapp.

    Strata: labelled `cut_in` events and hard negatives with `t_cross` in the main window, plus
    curved non-cut-in scenes (5 s ego yaw change >= 5 deg). When a stratum has fewer candidates
    than requested, every available candidate is kept with its type tag.
    """
    shard = load_shard(Path(shard_path))
    labels = _load_csv(Path(labels_csv), LABEL_COLS, "labels_csv")
    labels = _main_window(labels[labels["event_type"] == "cut_in"])
    hardneg = _main_window(_load_csv(Path(hardneg_csv), HARDNEG_COLS, "hardneg_csv"))
    preds = _index_predictions(model_preds)
    model_cols = {name: set(model_preds[name].columns) for name in preds}

    rng = np.random.default_rng(seed)
    chosen = (
        _sample(_event_candidates(shard, labels, "cut_in"), n_cutin, rng)
        + _sample(_event_candidates(shard, hardneg, "hard_negative"), n_hardneg, rng)
        + _curve_candidates(shard, labels, hardneg, rng, n_curve)
    )
    scenarios = [_scenario_payload(shard, cand, preds, model_cols) for cand in chosen]
    actual = {kind: sum(sc["type"] == kind for sc in scenarios) for kind in SCENARIO_TYPES}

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
            "frame": "ego-relative per timestep: x forward (m), y left (m)",
            "models": sorted(preds),
            "counts": {
                "requested": {"cut_in": int(n_cutin), "hard_negative": int(n_hardneg), "curve": int(n_curve)},
                "actual": actual,
            },
        },
        "scenarios": scenarios,
    }
    assert tuple(bundle) == WEBAPP_BUNDLE_REQUIRED_KEYS
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return out_json


def read_model_preds(specs: list[str]) -> dict[str, pd.DataFrame]:
    """Parse `NAME=path.(csv|parquet)` CLI specs into model prediction tables."""
    out: dict[str, pd.DataFrame] = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--pred expects NAME=PATH, got {spec!r}")
        p = Path(path).expanduser()
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, dtype={"seq_id": str, "track_id": str})
        out[name] = df
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the T-SUM webapp scenario bundle.")
    parser.add_argument("--shard", type=Path, help="BEV cache shard directory (e.g. ~/tsum_data/cache/val)")
    parser.add_argument("--labels", type=Path, help="cut-in labels CSV (LABEL_COLS)")
    parser.add_argument("--hardneg", type=Path, help="hard negatives CSV (HARDNEG_COLS)")
    parser.add_argument("--pred", action="append", default=[], metavar="NAME=PATH",
                        help="per-frame model predictions (repeatable), e.g. M3=m3_alarm.csv")
    parser.add_argument("--out", type=Path, required=True, help="output bundle JSON path")
    parser.add_argument("--n-cutin", type=int, default=15)
    parser.add_argument("--n-hardneg", type=int, default=15)
    parser.add_argument("--n-curve", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", type=Path, metavar="DIR",
                        help="build a synthetic mock workspace in DIR and export from it (UI development)")
    args = parser.parse_args(argv)

    if args.mock is not None:
        from tsum.schema import make_mock_workspace

        ws = make_mock_workspace(args.mock, n_seqs=8)
        preds = _mock_model_preds(ws["cache_val"])
        out = export_webapp_bundle(ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"], preds,
                                   args.out, args.n_cutin, args.n_hardneg, args.n_curve, args.seed)
    else:
        if not (args.shard and args.labels and args.hardneg):
            parser.error("--shard, --labels and --hardneg are required unless --mock is given")
        out = export_webapp_bundle(args.shard.expanduser(), args.labels.expanduser(), args.hardneg.expanduser(),
                                   read_model_preds(args.pred), args.out, args.n_cutin, args.n_hardneg,
                                   args.n_curve, args.seed)
    print(out)
    return 0


def _mock_model_preds(shard_path: Path) -> dict[str, pd.DataFrame]:
    """Synthetic M1/M3/M5/M6 tables for UI development only (never used for reported numbers)."""
    shard = load_shard(shard_path)
    rows: dict[str, list[tuple[Any, ...]]] = {"M1": [], "M3": [], "M5": [], "M6": []}
    for seq_id, row in sorted(shard.seq_to_row.items()):
        for slot, track_id in sorted(shard.track_ids_of(row).items()):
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
