"""[Track 1] Map-based cut-in label / hard-negative extraction wrapping sehyun_1130 rules.

`sehyun_1130/{av2_lanes.py, rules.py}` are loaded read-only from `sehyun_dir`; nothing in that
directory is ever modified.
"""
from __future__ import annotations

from collections.abc import Iterable
from functools import partial
import importlib.util
from multiprocessing import get_context
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from tsum.schema import (
    EXCLUDE_COLS,
    HARDNEG_COLS,
    HZ,
    LABEL_COLS,
    LABEL_FRAMES,
    T_CROSS_MAIN_MIN,
    validate_dataframe,
)

EGO_TRACK_ID = "AV"
# 라벨 대상 객체 유형 (AV2 object_type)
LABEL_OBJECT_TYPES: frozenset[str] = frozenset({"vehicle", "bus"})
FRAGMENT_CATEGORY = 0
# 진행 방향 차이가 이 값을 넘으면 대향 차량으로 간주
OPPOSITE_ANGLE = np.deg2rad(135.0)
X_LE20M = 20.0

HARDNEG_REASON_MAP: dict[str, str] = {
    "crossing_traffic": "crossing",
    "crossed_through": "crossing",
    "left_within_1s": "lane_encroachment",
}
AMBIGUOUS_HARDNEG_REASON = "lane_encroachment"

OUT_FILES: dict[str, str] = {
    "labels": "labels_v0.3.1.csv",
    "hard_negatives": "hard_negatives.csv",
    "exclude_early": "excludes/t_cross_44미만.csv",
    "exclude_20m": "excludes/20m초과.csv",
    "exclude_frag": "excludes/track_fragment_라벨분.csv",
}

PARQUET_COLS = (
    "track_id", "object_type", "object_category", "timestep",
    "position_x", "position_y", "heading",
)

_MODULE_CACHE: dict[tuple[str, str], ModuleType] = {}


def _load_sehyun_module(sehyun_dir: Path, name: str) -> ModuleType:
    """Import `sehyun_dir/<name>.py` read-only under a path-unique module name."""
    sehyun_dir = Path(sehyun_dir).resolve()
    key = (str(sehyun_dir), name)
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]
    path = sehyun_dir / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"sehyun_1130 module not found: {path}")
    uniq = f"_tsum_sehyun_{abs(hash(str(sehyun_dir)))}_{name}"
    spec = importlib.util.spec_from_file_location(uniq, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(sehyun_dir))  # sibling imports (e.g. `common`)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(sehyun_dir))
    _MODULE_CACHE[key] = module
    return module


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _track_arrays(df: pd.DataFrame, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (xy[T,2], heading[T]) on a dense timestep grid, NaN where unobserved."""
    xy = np.full((n_steps, 2), np.nan)
    hd = np.full(n_steps, np.nan)
    t = df["timestep"].to_numpy(dtype=np.int64)
    xy[t, 0] = df["position_x"].to_numpy(dtype=np.float64)
    xy[t, 1] = df["position_y"].to_numpy(dtype=np.float64)
    hd[t] = df["heading"].to_numpy(dtype=np.float64)
    return xy, hd


def _fill_segments(seq: list[Any]) -> list[Any]:
    """Forward-fill then back-fill None ego segments."""
    out = list(seq)
    last = None
    for i, s in enumerate(out):
        if s is None:
            out[i] = last
        else:
            last = s
    nxt = None
    for i in range(len(out) - 1, -1, -1):
        if out[i] is None:
            out[i] = nxt
        else:
            nxt = out[i]
    return out


def _ego_lane_change(
    av2_lanes: ModuleType,
    corridors: dict[Any, tuple[np.ndarray, ...]],
    segs: list[Any],
    ego_xy: np.ndarray,
    ego_ok: np.ndarray,
    margin: int,
) -> np.ndarray:
    """Spec 5-1 2): flag `t` if any ego position in `[t-margin, t+margin]`, projected onto the
    centerline corridor of frame `t`, lies outside the lane (`|d| > w/2`)."""
    n = len(segs)
    flag = np.zeros(n, dtype=bool)
    ok_idx = np.flatnonzero(ego_ok)
    for sid, (line, hl, hr, c_inter) in corridors.items():
        ts = np.array([t for t in range(n) if segs[t] == sid], dtype=np.int64)
        if ts.size == 0:
            continue
        d, w, *_ = av2_lanes.project(ego_xy[ok_idx], line, hl, hr, c_inter)
        out = np.zeros(n, dtype=bool)
        out[ok_idx] = np.isfinite(d) & np.isfinite(w) & (np.abs(d) > w / 2.0)
        if not out.any():
            continue
        csum = np.concatenate([[0], np.cumsum(out)])
        lo, hi = np.maximum(ts - margin, 0), np.minimum(ts + margin, n - 1)
        flag[ts] = (csum[hi + 1] - csum[lo]) > 0
    return flag


def _speed(xy: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Speed [m/s] from central/forward differences over observed frames only (gaps bridged)."""
    speed = np.full(len(xy), np.nan)
    t = np.flatnonzero(obs)
    if t.size < 2:
        return speed
    vx = np.gradient(xy[t, 0], t) * HZ
    vy = np.gradient(xy[t, 1], t) * HZ
    speed[t] = np.hypot(vx, vy)
    return speed


def extract_scenario_labels(
    parquet_path: Path, map_path: Path, sehyun_dir: Path
) -> tuple[list[dict], list[dict], list[dict]]:
    """Label one AV2 MF scenario with sehyun_1130 `rules.label_track` on the map lane corridor.

    Returns `(label_rows, hardneg_rows, frag_rows)` with `LABEL_COLS`, `HARDNEG_COLS`,
    `EXCLUDE_COLS` keys. `frag_rows` lists labelled tracks whose `object_category == 0`.
    Label rows additionally carry `x_at_cross` (dropped when written with `LABEL_COLS`).
    """
    av2_lanes = _load_sehyun_module(sehyun_dir, "av2_lanes")
    rules = _load_sehyun_module(sehyun_dir, "rules")
    rule_version = str(getattr(rules, "RULE_VERSION", "v0.3.1"))

    df = pd.read_parquet(parquet_path, columns=list(PARQUET_COLS))
    df["track_id"] = df["track_id"].astype(str)
    seq_id = Path(parquet_path).parent.name
    n_steps = int(df["timestep"].max()) + 1

    ego_df = df[df["track_id"] == EGO_TRACK_ID]
    if ego_df.empty:
        raise ValueError(f"{parquet_path}: ego track '{EGO_TRACK_ID}' not found")
    ego_xy, ego_h = _track_arrays(ego_df, n_steps)
    ego_ok = np.isfinite(ego_xy).all(axis=1) & np.isfinite(ego_h)

    lane_map = av2_lanes.LaneMap(map_path)
    raw_segs = [None] * n_steps
    ok_idx = np.flatnonzero(ego_ok)
    for t, sid in zip(ok_idx, lane_map.ego_segments(ego_xy[ok_idx], ego_h[ok_idx])):
        raw_segs[int(t)] = sid
    segs = _fill_segments(raw_segs)
    visited = {s for s in raw_segs if s is not None}

    corridors: dict[Any, tuple[np.ndarray, ...]] = {}
    for sid in visited:
        corridors[sid] = lane_map.corridor(sid, visited)
    seg_masks = {sid: np.array([s == sid for s in segs]) for sid in visited}
    ego_lc = _ego_lane_change(
        av2_lanes, corridors, segs, ego_xy, ego_ok, int(getattr(rules, "EGO_LC_MARGIN", 20)))

    cos_e, sin_e = np.cos(ego_h), np.sin(ego_h)
    label_rows: list[dict] = []
    hardneg_rows: list[dict] = []
    frag_rows: list[dict] = []

    actors = df[(df["track_id"] != EGO_TRACK_ID) & (df["object_type"].isin(LABEL_OBJECT_TYPES))]
    for track_id, tdf in actors.groupby("track_id", sort=True):
        xy, hd = _track_arrays(tdf, n_steps)
        obs = np.isfinite(xy).all(axis=1) & ego_ok
        if obs.sum() < 2:
            continue

        # ego-frame coordinates
        dx, dy = xy[:, 0] - ego_xy[:, 0], xy[:, 1] - ego_xy[:, 1]
        x_ego = cos_e * dx + sin_e * dy
        y_ego = -sin_e * dx + cos_e * dy

        d = np.full(n_steps, np.nan)
        w = np.full(n_steps, np.nan)
        tang = np.full(n_steps, np.nan)
        inter = np.zeros(n_steps, dtype=bool)
        lat = np.full(n_steps, np.nan)
        for sid in visited:
            m = obs & seg_masks[sid]
            if not m.any():
                continue
            line, hl, hr, c_inter = corridors[sid]
            dd, ww, tt, ii, ss = av2_lanes.project(xy[m], line, hl, hr, c_inter)
            d[m], w[m], tang[m], inter[m], lat[m] = dd, ww, tt, ii, ss

        speed = _speed(xy, np.isfinite(xy).all(axis=1))
        angle = np.abs(_wrap(hd - tang))
        opposite = np.isfinite(angle) & (angle > OPPOSITE_ANGLE)

        events, rejected = rules.label_track(
            x_ego, d, w,
            ego_lane_change=ego_lc, opposite=opposite, speed=speed, angle=angle,
            y=y_ego, inter=inter, lat=lat,
        )

        tid = str(track_id)
        is_frag = int(tdf["object_category"].iloc[0]) == FRAGMENT_CATEGORY
        for ev, t, side in events:
            t = int(t)
            label_rows.append({
                "seq_id": seq_id, "track_id": tid, "event_type": ev,
                "t_start_idx": t - LABEL_FRAMES, "t_cross_idx": t, "t_end_idx": t,
                "side": side, "rule_version": rule_version,
                "x_at_cross": float(x_ego[t]),
            })
            if ev != "cut_in":
                hardneg_rows.append({
                    "seq_id": seq_id, "track_id": tid, "t_cross_idx": t,
                    "reason": AMBIGUOUS_HARDNEG_REASON, "x_at_cross": float(x_ego[t]),
                })
        for t, reason in rejected:
            mapped = HARDNEG_REASON_MAP.get(reason)
            if mapped is None:
                continue
            t = int(t)
            hardneg_rows.append({
                "seq_id": seq_id, "track_id": tid, "t_cross_idx": t,
                "reason": mapped, "x_at_cross": float(x_ego[t]),
            })
        if is_frag and events:
            frag_rows.append({"seq_id": seq_id, "track_id": tid, "reason": "track_fragment"})

    return label_rows, hardneg_rows, frag_rows


def _scenario_paths(av2_split_dir: Path, seq_ids: Iterable[str] | None) -> list[tuple[Path, Path]]:
    av2_split_dir = Path(av2_split_dir)
    if seq_ids is None:
        dirs = sorted(p for p in av2_split_dir.iterdir() if p.is_dir())
    else:
        dirs = [av2_split_dir / s for s in seq_ids]
    out = []
    for d in dirs:
        sid = d.name
        p, m = d / f"scenario_{sid}.parquet", d / f"log_map_archive_{sid}.json"
        if not p.is_file() or not m.is_file():
            raise FileNotFoundError(f"missing scenario parquet/map under {d}")
        out.append((p, m))
    return out


def _run_one(paths: tuple[Path, Path], sehyun_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    return extract_scenario_labels(paths[0], paths[1], sehyun_dir)


def extract_split_labels(
    av2_split_dir: Path,
    out_dir: Path,
    sehyun_dir: Path,
    workers: int = 16,
    seq_ids: list[str] | None = None,
) -> dict[str, Path]:
    """Label every scenario of an AV2 MF split and write labels / hard negatives / exclusion CSVs."""
    jobs = _scenario_paths(av2_split_dir, seq_ids)
    fn = partial(_run_one, sehyun_dir=Path(sehyun_dir))
    if workers <= 1 or len(jobs) <= 1:
        results = [fn(j) for j in jobs]
    else:
        with get_context("spawn").Pool(workers) as pool:
            results = pool.map(fn, jobs, chunksize=max(1, len(jobs) // (workers * 8)))

    labels = [r for res in results for r in res[0]]
    hardnegs = [r for res in results for r in res[1]]
    frags = [r for res in results for r in res[2]]

    df_l = pd.DataFrame(labels, columns=[*LABEL_COLS, "x_at_cross"])
    df_h = pd.DataFrame(hardnegs, columns=HARDNEG_COLS)
    cut = df_l[df_l["event_type"] == "cut_in"]
    early = cut[cut["t_cross_idx"] < T_CROSS_MAIN_MIN].assign(reason="t_cross_lt_44")
    far = cut[cut["x_at_cross"] > X_LE20M].assign(reason="x_at_cross_gt_20m")

    out_dir = Path(out_dir)
    (out_dir / "excludes").mkdir(parents=True, exist_ok=True)
    paths = {k: out_dir / v for k, v in OUT_FILES.items()}
    sort_l = ["seq_id", "track_id", "t_cross_idx"]
    df_l.sort_values(sort_l).to_csv(paths["labels"], columns=list(LABEL_COLS), index=False)
    df_h.sort_values(sort_l).to_csv(paths["hard_negatives"], index=False)
    for key, frame in (("exclude_early", early), ("exclude_20m", far)):
        frame.drop_duplicates(["seq_id", "track_id"]).sort_values(["seq_id", "track_id"]).to_csv(
            paths[key], columns=list(EXCLUDE_COLS), index=False)
    pd.DataFrame(frags, columns=EXCLUDE_COLS).drop_duplicates().sort_values(
        ["seq_id", "track_id"]).to_csv(paths["exclude_frag"], index=False)
    return paths


_PARITY_KEY = ("seq_id", "track_id", "t_cross_idx", "event_type")


def _key_set(df: pd.DataFrame, name: str) -> set[tuple[str, str, int, str]]:
    validate_dataframe(df, _PARITY_KEY, name)
    return {
        (str(s), str(t), int(c), str(e).strip())
        for s, t, c, e in df[list(_PARITY_KEY)].itertuples(index=False, name=None)
    }


def _compare(ext: set, ref: set) -> dict[str, object]:
    match = ext & ref
    union = ext | ref
    recall = len(match) / len(ref) if ref else 1.0
    precision = len(match) / len(ext) if ext else (1.0 if not ref else 0.0)
    return {
        "n_extracted": len(ext),
        "n_reference": len(ref),
        "n_match": len(match),
        "recall": recall,
        "precision": precision,
        "exact_match_rate": len(match) / len(union) if union else 1.0,
        "missing": sorted(ref - ext),
        "extra": sorted(ext - ref),
    }


def verify_val_parity(
    extracted_csv: Path,
    reference_csv: Path,
    min_score: float = 0.99,
    strict: bool = False,
    extracted_hardneg_csv: Path | None = None,
    reference_hardneg_csv: Path | None = None,
) -> dict[str, object]:
    """Compare extracted mf_val labels with sehyun_1130 `labels_v0.3.1.csv`.

    Keys compared: `(seq_id, track_id, t_cross_idx, event_type)`. Returns a report with recall
    (reference coverage), precision, exact-match rate and mismatch lists. If both hard-negative
    CSVs are given, `(seq_id, track_id, t_cross_idx, reason)` parity is reported under
    `"hard_negatives"` and also gates `passed`. `strict=True` raises `ValueError` when any recall
    or precision is below `min_score`.
    """
    ext = _key_set(pd.read_csv(extracted_csv, dtype={"seq_id": str, "track_id": str}), "extracted")
    ref = _key_set(pd.read_csv(reference_csv, dtype={"seq_id": str, "track_id": str}), "reference")
    report = _compare(ext, ref)
    scores = [report["recall"], report["precision"]]
    if (extracted_hardneg_csv is None) != (reference_hardneg_csv is None):
        raise ValueError("pass both extracted_hardneg_csv and reference_hardneg_csv, or neither")
    if extracted_hardneg_csv is not None:
        hn_key = ("seq_id", "track_id", "t_cross_idx", "reason")

        def hn_set(path: Path, name: str) -> set:
            df = pd.read_csv(path, dtype={"seq_id": str, "track_id": str})
            validate_dataframe(df, hn_key, name)
            return {(str(a), str(b), int(c), str(d).strip())
                    for a, b, c, d in df[list(hn_key)].itertuples(index=False, name=None)}

        hn = _compare(hn_set(extracted_hardneg_csv, "extracted hard negatives"),
                      hn_set(reference_hardneg_csv, "reference hard negatives"))  # type: ignore[arg-type]
        report["hard_negatives"] = hn
        scores += [hn["recall"], hn["precision"]]
    report["passed"] = all(s >= min_score for s in scores)  # type: ignore[operator]
    if strict and not report["passed"]:
        raise ValueError(f"mf_val label/hard-negative parity below {min_score}: {scores}")
    return report
