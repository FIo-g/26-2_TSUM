"""Map-based cut-in label extraction (sehyun_rules parity) and hard-negative extraction (Track 1)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import logging
import math
from pathlib import Path
import re
import sys
from typing import Any
import unicodedata

import numpy as np
import pandas as pd

from tsum.schema import (
    EXCLUDE_COLS,
    HARDNEG_COLS,
    HZ,
    LABEL_COLS,
    LABEL_FRAMES,
    T_CROSS_ALL_MIN,
    T_CROSS_MAIN_MAX,
    T_CROSS_MAIN_MIN,
    validate_dataframe,
)

LOGGER = logging.getLogger(__name__)
N_FRAMES = 110
TARGET_TYPES: tuple[str, ...] = ("vehicle", "bus")
_INT_WITH_ZERO_DECIMALS = re.compile(r"^(-?\d+)(?:\.0+)?$")
_SEHYUN_CACHE: dict[Path, tuple[Any, Any]] = {}


def _normalize_id(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    return m.group(1) if m else s


def _load_sehyun_modules(sehyun_dir: Path) -> tuple[Any, Any]:
    """Load `av2_lanes` and `rules` from the exact `sehyun_dir` without polluting `sys.modules`."""
    resolved = Path(sehyun_dir).resolve()
    cached = _SEHYUN_CACHE.get(resolved)
    if cached is not None:
        return cached

    def load_mod(name: str) -> Any:
        path = resolved / f"{name}.py"
        if not path.is_file():
            raise FileNotFoundError(f"Missing sehyun module: {path}")
        spec = importlib.util.spec_from_file_location(f"_sehyun_{abs(hash(resolved))}_{name}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    dir_str = str(resolved)
    added = dir_str not in sys.path
    if added:
        sys.path.insert(0, dir_str)
    try:
        mods = (load_mod("av2_lanes"), load_mod("rules"))
    finally:
        if added and dir_str in sys.path:
            sys.path.remove(dir_str)
    _SEHYUN_CACHE[resolved] = mods
    return mods


def _to_ego_frame(xy: np.ndarray, ego_xy: np.ndarray, ego_h: float) -> np.ndarray:
    dx, dy = xy[:, 0] - ego_xy[0], xy[:, 1] - ego_xy[1]
    c, s = np.cos(ego_h), np.sin(ego_h)
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)


def _angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def _detect_lane_encroachments(
    x: np.ndarray,
    d: np.ndarray,
    w: np.ndarray,
    y: np.ndarray,
    ego_lane_change: np.ndarray,
    opposite: np.ndarray,
    speed: np.ndarray,
    angle: np.ndarray,
    rules_mod: Any,
    *,
    has_cutin: bool,
    crossing_ts: set[int],
    margin: float = 0.35,
    min_approach: float = 0.3,
    min_retreat: float = 0.2,
) -> list[tuple[int, float]]:
    # shortcut: geometric encroachment heuristic tuned without desktop 어려운음성목록.csv preflight; refine thresholds after desktop inspection.
    if has_cutin:
        return []
    n = len(d)
    stay_frames = int(getattr(rules_mod, "STAY_FRAMES", 10))
    t_min = int(getattr(rules_mod, "T_CROSS_MIN", T_CROSS_ALL_MIN))
    t_max = min(n - 1 - stay_frames, int(getattr(rules_mod, "T_CROSS_MAX", T_CROSS_MAIN_MAX)))
    x_min = float(getattr(rules_mod, "X_MIN", 0.0))
    x_max = float(getattr(rules_mod, "X_MAX", 30.0))
    min_speed = float(getattr(rules_mod, "MIN_SPEED", 1.0))
    max_cross_angle = float(getattr(rules_mod, "MAX_CROSS_ANGLE", np.deg2rad(45)))
    y_max = getattr(rules_mod, "Y_MAX", 8.0)
    w_max = getattr(rules_mod, "W_MAX", 4.4)
    eps = float(getattr(rules_mod, "EPS", 1e-6))

    valid = np.isfinite(d) & np.isfinite(w) & np.isfinite(x)
    abs_d = np.abs(d)
    hits: list[tuple[int, float]] = []
    last_hit = -LABEL_FRAMES - 1

    for t in range(max(1, t_min), max(1, t_max + 1)):
        if t - last_hit < LABEL_FRAMES or t in crossing_ts or not valid[t]:
            continue
        if not (x_min <= x[t] <= x_max):
            continue
        if np.any(ego_lane_change[t : min(n, t + stay_frames + 1)]) or opposite[t]:
            continue
        if np.isfinite(angle[t]) and angle[t] > max_cross_angle:
            continue
        if np.isfinite(speed[t]) and speed[t] < min_speed:
            continue
        if y_max is not None and np.isfinite(y[t]) and abs(y[t]) > float(y_max) + eps:
            continue
        if w_max is not None and w[t] > float(w_max) + eps:
            continue

        # Local closest approach near or slightly inside the lane boundary from an adjacent lane
        if abs_d[t] > w[t] / 2 + margin:
            continue
        if valid[t - 1] and abs_d[t - 1] < abs_d[t]:
            continue
        if t + 1 < n and valid[t + 1] and abs_d[t + 1] < abs_d[t]:
            continue

        lo = max(0, t - LABEL_FRAMES)
        hi = min(n - 1, t + stay_frames + 5)
        b_idx = np.flatnonzero(valid[lo:t]) + lo
        a_idx = np.flatnonzero(valid[t + 1 : hi + 1]) + (t + 1)
        if len(b_idx) < 3 or len(a_idx) < 3:
            continue

        d_before = d[b_idx]
        side_sign = float(np.sign(d_before[0]))
        if side_sign == 0.0:
            continue
        # Must originate from the adjacent lane on one side and actually approach toward ego lane
        if not (np.all(np.sign(d_before) == side_sign) and np.all(np.abs(d_before) < 1.5 * w[b_idx])):
            continue
        if not np.any(np.abs(d_before) > w[b_idx] / 2):
            continue
        if np.max(np.abs(d_before)) - abs_d[t] < min_approach:
            continue

        d_after = d[a_idx]
        w_after = w[a_idx]
        # Exclude cut-ins (staying inside 1s) and opposite-side crossings
        stay_end = np.flatnonzero((a_idx <= t + stay_frames))
        if len(stay_end) > 0 and np.all(np.abs(d_after[stay_end]) <= w_after[stay_end] / 2):
            continue
        if np.any((np.abs(d_after) > w_after / 2) & (np.sign(d_after) == -side_sign)):
            continue
        same_side_after = d_after[np.sign(d_after) == side_sign]
        if len(same_side_after) == 0:
            continue
        retreat = float(np.max(side_sign * same_side_after) - side_sign * d[t])
        if retreat >= min_retreat and np.any((np.abs(d_after) > w_after / 2) & (np.sign(d_after) == side_sign)):
            hits.append((t, float(x[t])))
            last_hit = t
    return hits


def _extract_scenario_details(
    parquet_path: Path,
    map_path: Path,
    sehyun_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    av2_lanes, rules = _load_sehyun_modules(sehyun_dir)
    parquet_path = Path(parquet_path)
    map_path = Path(map_path)
    df = pd.read_parquet(parquet_path)
    if parquet_path.stem.startswith("scenario_"):
        sid = _normalize_id(parquet_path.stem[len("scenario_") :])
    elif "scenario_id" in df.columns and not df.empty:
        sid = _normalize_id(df["scenario_id"].iloc[0])
    else:
        sid = _normalize_id(parquet_path.parent.name)

    lane_map = av2_lanes.LaneMap(map_path)
    ego = df[df["track_id"].astype(str) == "AV"].sort_values("timestep")
    if ego.empty:
        raise ValueError(f"Missing AV track in {parquet_path}")

    n_frames = max(N_FRAMES, int(df["timestep"].max()) + 1) if not df.empty else N_FRAMES
    ego_xy = np.full((n_frames, 2), np.nan, dtype=np.float64)
    ego_h = np.full(n_frames, np.nan, dtype=np.float64)
    ego_ts = ego["timestep"].to_numpy(dtype=np.int64)
    ego_xy[ego_ts] = ego[["position_x", "position_y"]].to_numpy(dtype=np.float64)
    ego_h[ego_ts] = ego["heading"].to_numpy(dtype=np.float64)

    seg_seq = lane_map.ego_segments(ego_xy, ego_h)
    visited = {s for s in seg_seq if s is not None}
    corridors: dict[Any, Any] = {}

    has_vel = {"velocity_x", "velocity_y"}.issubset(df.columns)
    has_cat = "object_category" in df.columns
    tg = df[(df["track_id"].astype(str) != "AV") & df["object_type"].isin(TARGET_TYPES)]

    tracks: dict[str, dict[str, Any]] = {}
    for tid, g in tg.groupby("track_id", sort=False):
        g = g.sort_values("timestep")
        a: dict[str, Any] = {
            k: np.full(n_frames, np.nan, dtype=np.float64)
            for k in ("x", "y", "d", "w", "s", "px", "py", "h", "lane_dir", "speed")
        }
        a["inter"] = np.zeros(n_frames, dtype=bool)
        ts = g["timestep"].to_numpy(dtype=np.int64)
        px = g["position_x"].to_numpy(dtype=np.float64)
        py = g["position_y"].to_numpy(dtype=np.float64)
        a["px"][ts] = px
        a["py"][ts] = py
        a["h"][ts] = g["heading"].to_numpy(dtype=np.float64)
        if has_vel:
            a["speed"][ts] = np.hypot(
                g["velocity_x"].to_numpy(dtype=np.float64),
                g["velocity_y"].to_numpy(dtype=np.float64),
            )
        elif len(ts) > 1:
            t_sec = ts.astype(np.float64) / HZ
            a["speed"][ts] = np.hypot(np.gradient(px, t_sec), np.gradient(py, t_sec))
        else:
            a["speed"][ts] = 0.0
        a["obj_cat"] = int(g["object_category"].iloc[0]) if has_cat else -1
        tracks[str(tid)] = a

    for t in range(n_frames):
        if not np.isfinite(ego_h[t]):
            continue
        ids = [tid for tid, a in tracks.items() if np.isfinite(a["px"][t])]
        if not ids:
            continue
        pts = np.array([[tracks[i]["px"][t], tracks[i]["py"][t]] for i in ids], dtype=np.float64)
        rel = _to_ego_frame(pts, ego_xy[t], ego_h[t])
        if seg_seq[t] is not None:
            if seg_seq[t] not in corridors:
                corridors[seg_seq[t]] = lane_map.corridor(seg_seq[t], visited)
            d, w, ld, on_inter, s_raw = av2_lanes.project(pts, *corridors[seg_seq[t]])
        else:
            d = w = ld = s_raw = np.full(len(ids), np.nan, dtype=np.float64)
            on_inter = np.zeros(len(ids), dtype=bool)
        for k, tid in enumerate(ids):
            a = tracks[tid]
            a["x"][t], a["y"][t], a["d"][t], a["w"][t], a["lane_dir"][t] = (
                rel[k, 0],
                rel[k, 1],
                d[k],
                w[k],
                ld[k],
            )
            a["inter"][t] = bool(on_inter[k])
            a["s"][t] = s_raw[k]

    ego_lc_margin = int(getattr(rules, "EGO_LC_MARGIN", 20))
    lane_changes = np.zeros(n_frames, dtype=bool)
    for t in range(n_frames):
        if seg_seq[t] is None:
            continue
        if seg_seq[t] not in corridors:
            corridors[seg_seq[t]] = lane_map.corridor(seg_seq[t], visited)
        lo, hi = max(0, t - ego_lc_margin), min(n_frames, t + ego_lc_margin + 1)
        win = ego_xy[lo:hi]
        win = win[np.isfinite(win[:, 0])]
        ed, ew, _, _, _ = av2_lanes.project(win, *corridors[seg_seq[t]])
        ok = np.isfinite(ed) & np.isfinite(ew)
        lane_changes[t] = bool(np.any(np.abs(ed[ok]) > ew[ok] / 2))

    rule_version = str(getattr(rules, "RULE_VERSION", "v0.3.1"))
    label_rows: list[dict[str, Any]] = []
    hardneg_rows: list[dict[str, Any]] = []
    frag_rows: list[dict[str, Any]] = []
    gt20_rows: list[dict[str, Any]] = []

    for tid, a in tracks.items():
        tid_norm = _normalize_id(tid)
        a["angle"] = _angle_diff(a["h"], a["lane_dir"])
        ego_based = _angle_diff(a["h"], ego_h)
        a["opposite"] = np.where(np.isfinite(a["angle"]), a["angle"], ego_based) > (np.pi / 2)

        events, rejected = rules.label_track(
            a["x"],
            a["d"],
            a["w"],
            lane_changes,
            a["opposite"],
            speed=a["speed"],
            angle=a["angle"],
            y=a["y"],
            inter=a["inter"],
            lat=a["s"],
        )
        has_gt20 = False
        for ev, t, side in events:
            t_int = int(t)
            label_rows.append({
                "seq_id": sid,
                "track_id": tid_norm,
                "event_type": ev,
                "t_start_idx": t_int - LABEL_FRAMES,
                "t_cross_idx": t_int,
                "t_end_idx": t_int,
                "side": side,
                "rule_version": rule_version,
            })
            if ev == "cut_in" and np.isfinite(a["x"][t_int]) and float(a["x"][t_int]) > 20.0:
                has_gt20 = True

        if events and a["obj_cat"] == 0:
            frag_rows.append({"seq_id": sid, "track_id": tid_norm, "reason": "track_fragment"})
        if has_gt20:
            gt20_rows.append({"seq_id": sid, "track_id": tid_norm, "reason": "x_gt_20m"})

        crossing_ts: set[int] = set()
        for t, reason in rejected:
            if reason in ("crossing_traffic", "crossed_through"):
                t_int = int(t)
                crossing_ts.add(t_int)
                x_val = a["x"][t_int]
                hardneg_rows.append({
                    "seq_id": sid,
                    "track_id": tid_norm,
                    "t_cross_idx": t_int,
                    "reason": "crossing",
                    "x_at_cross": round(float(x_val), 2) if np.isfinite(x_val) else np.nan,
                })

        for t_enc, x_enc in _detect_lane_encroachments(
            a["x"],
            a["d"],
            a["w"],
            a["y"],
            lane_changes,
            a["opposite"],
            a["speed"],
            a["angle"],
            rules,
            has_cutin=bool(events),
            crossing_ts=crossing_ts,
        ):
            hardneg_rows.append({
                "seq_id": sid,
                "track_id": tid_norm,
                "t_cross_idx": int(t_enc),
                "reason": "lane_encroachment",
                "x_at_cross": round(float(x_enc), 2),
            })

    return label_rows, hardneg_rows, frag_rows, gt20_rows


def extract_scenario_labels(
    parquet_path: Path,
    map_path: Path,
    sehyun_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract cut-in labels, hard negatives, and track-fragment exclusions for one scenario."""
    label_rows, hardneg_rows, frag_rows, _ = _extract_scenario_details(parquet_path, map_path, sehyun_dir)
    return label_rows, hardneg_rows, frag_rows


def _extract_scene_worker(
    args: tuple[Path, Path, Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str | None]:
    parquet_path, map_path, sehyun_dir = args
    try:
        lbl, hn, frag, gt20 = _extract_scenario_details(parquet_path, map_path, sehyun_dir)
        return lbl, hn, frag, gt20, None
    except Exception as exc:  # keep full split extraction moving if a single AV2 scene is malformed
        return [], [], [], [], f"{parquet_path.parent.name}: {type(exc).__name__}: {exc}"


def _write_table(rows: list[dict[str, Any]], cols: tuple[str, ...], path: Path, sort_cols: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=list(cols)) if rows else pd.DataFrame(columns=list(cols))
    if not df.empty:
        df = df.sort_values(sort_cols, kind="mergesort")
    df.to_csv(path, index=False)
    return path


def extract_split_labels(
    av2_split_dir: Path,
    out_dir: Path,
    sehyun_dir: Path,
    workers: int = 16,
    seq_ids: list[str] | None = None,
) -> dict[str, Path]:
    """Extract labels, hard negatives, and exclusion CSVs across an AV2 split directory."""
    split_dir = Path(av2_split_dir)
    out_dir = Path(out_dir)
    sehyun_dir = Path(sehyun_dir)
    wanted = None if seq_ids is None else {_normalize_id(s) for s in seq_ids}

    jobs: list[tuple[Path, Path, Path]] = []
    for p in sorted(split_dir.iterdir()):
        if not p.is_dir():
            continue
        if wanted is not None and _normalize_id(p.name) not in wanted:
            continue
        pq = p / f"scenario_{p.name}.parquet"
        mp = p / f"log_map_archive_{p.name}.json"
        if pq.is_file() and mp.is_file():
            jobs.append((pq, mp, sehyun_dir))

    all_labels: list[dict[str, Any]] = []
    all_hardnegs: list[dict[str, Any]] = []
    all_frags: list[dict[str, Any]] = []
    all_gt20: list[dict[str, Any]] = []
    errors: list[str] = []

    if workers <= 1 or len(jobs) <= 1:
        results = [_extract_scene_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            results = list(ex.map(_extract_scene_worker, jobs, chunksize=8))

    for lbl, hn, frag, gt20, err in results:
        all_labels.extend(lbl)
        all_hardnegs.extend(hn)
        all_frags.extend(frag)
        all_gt20.extend(gt20)
        if err:
            errors.append(err)
    if errors:
        LOGGER.warning("Encountered %d scene errors during label extraction (sample: %s)", len(errors), errors[:5])

    early_rows: list[dict[str, Any]] = []
    seen_early: set[tuple[str, str]] = set()
    for row in all_labels:
        if row["event_type"] == "cut_in" and int(row["t_cross_idx"]) < T_CROSS_MAIN_MIN:
            key = (str(row["seq_id"]), str(row["track_id"]))
            if key not in seen_early:
                seen_early.add(key)
                early_rows.append({"seq_id": key[0], "track_id": key[1], "reason": "t_cross_lt_44"})

    excl_dir = out_dir / "excludes"
    labels_path = _write_table(all_labels, LABEL_COLS, out_dir / "labels_v0.3.1.csv", ["seq_id", "track_id", "t_cross_idx"])
    hardneg_path = _write_table(all_hardnegs, HARDNEG_COLS, out_dir / "hard_negatives.csv", ["seq_id", "track_id", "t_cross_idx"])
    early_path = _write_table(early_rows, EXCLUDE_COLS, excl_dir / unicodedata.normalize("NFC", "t_cross_44미만.csv"), ["seq_id", "track_id"])
    gt20_path = _write_table(all_gt20, EXCLUDE_COLS, excl_dir / unicodedata.normalize("NFC", "20m초과.csv"), ["seq_id", "track_id"])
    frag_path = _write_table(all_frags, EXCLUDE_COLS, excl_dir / unicodedata.normalize("NFC", "track_fragment_라벨분.csv"), ["seq_id", "track_id"])

    return {
        "labels": labels_path,
        "hard_negatives": hardneg_path,
        "exclude_early": early_path,
        "exclude_20m": gt20_path,
        "exclude_frag": frag_path,
    }


def _set_pr(ext: set[tuple[str, str, int]], ref: set[tuple[str, str, int]]) -> tuple[float, float, int]:
    if not ext and not ref:
        return 1.0, 1.0, 0
    matched = len(ext & ref)
    recall = matched / len(ref) if ref else 1.0
    precision = matched / len(ext) if ext else 0.0
    return float(recall), float(precision), matched


def verify_val_parity(
    extracted_csv: Path,
    reference_csv: Path,
    *,
    min_score: float = 0.99,
    strict: bool = False,
    extracted_hardneg_csv: Path | None = None,
    reference_hardneg_csv: Path | None = None,
) -> dict[str, object]:
    """Compare extracted val labels and crossing hard negatives against frozen sehyun_1130 references."""
    if (extracted_hardneg_csv is None) != (reference_hardneg_csv is None):
        raise ValueError("extracted_hardneg_csv and reference_hardneg_csv must both be provided or both omitted")

    ext_df = pd.read_csv(extracted_csv, dtype={"seq_id": str, "track_id": str})
    ref_df = pd.read_csv(reference_csv, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(ext_df, ("seq_id", "track_id", "event_type", "t_cross_idx"), "extracted_csv")
    validate_dataframe(ref_df, ("seq_id", "track_id", "event_type", "t_cross_idx"), "reference_csv")

    def cutin_keys(df: pd.DataFrame) -> set[tuple[str, str, int]]:
        sub = df[df["event_type"].astype(str).str.strip() == "cut_in"]
        return {
            (_normalize_id(s), _normalize_id(t), int(tc))
            for s, t, tc in zip(sub["seq_id"], sub["track_id"], pd.to_numeric(sub["t_cross_idx"], errors="raise"))
        }

    ext_keys = cutin_keys(ext_df)
    ref_keys = cutin_keys(ref_df)
    recall, precision, matched = _set_pr(ext_keys, ref_keys)
    eff_min = 1.0 if strict else float(min_score)
    labels_passed = (ext_keys == ref_keys) if strict else (recall >= eff_min and precision >= eff_min)

    result: dict[str, object] = {
        "passed": bool(labels_passed),
        "strict": bool(strict),
        "min_score": float(min_score),
        "recall": recall,
        "precision": precision,
        "n_extracted": len(ext_keys),
        "n_reference": len(ref_keys),
        "n_matched": matched,
        "missing_sample": [list(k) for k in sorted(ref_keys - ext_keys)[:10]],
        "extra_sample": [list(k) for k in sorted(ext_keys - ref_keys)[:10]],
    }

    if extracted_hardneg_csv is not None and reference_hardneg_csv is not None:
        ext_hn = pd.read_csv(extracted_hardneg_csv, dtype={"seq_id": str, "track_id": str})
        ref_hn = pd.read_csv(reference_hardneg_csv, dtype={"seq_id": str, "track_id": str})
        req_hn = ("seq_id", "track_id", "t_cross_idx", "reason")
        validate_dataframe(ext_hn, req_hn, "extracted_hardneg_csv")
        validate_dataframe(ref_hn, req_hn, "reference_hardneg_csv")

        def hn_keys(df: pd.DataFrame, reason_val: str) -> set[tuple[str, str, int]]:
            sub = df[df["reason"].astype(str).str.strip() == reason_val]
            return {
                (_normalize_id(s), _normalize_id(t), int(tc))
                for s, t, tc in zip(sub["seq_id"], sub["track_id"], pd.to_numeric(sub["t_cross_idx"], errors="raise"))
            }

        ext_cross, ref_cross = hn_keys(ext_hn, "crossing"), hn_keys(ref_hn, "crossing")
        c_rec, c_prec, c_match = _set_pr(ext_cross, ref_cross)
        crossing_passed = (ext_cross == ref_cross) if strict else (c_rec >= eff_min and c_prec >= eff_min)

        ext_enc, ref_enc = hn_keys(ext_hn, "lane_encroachment"), hn_keys(ref_hn, "lane_encroachment")
        e_rec, e_prec, e_match = _set_pr(ext_enc, ref_enc)
        if e_rec < eff_min or e_prec < eff_min:
            LOGGER.warning(
                "Diagnostic lane_encroachment parity below min_score (recall=%.3f, precision=%.3f, ref=%d, ext=%d)",
                e_rec,
                e_prec,
                len(ref_enc),
                len(ext_enc),
            )

        result.update({
            "passed": bool(labels_passed and crossing_passed),
            "crossing_recall": c_rec,
            "crossing_precision": c_prec,
            "n_extracted_crossing": len(ext_cross),
            "n_reference_crossing": len(ref_cross),
            "n_matched_crossing": c_match,
            "lane_encroachment_recall": e_rec,
            "lane_encroachment_precision": e_prec,
            "n_extracted_lane_encroachment": len(ext_enc),
            "n_reference_lane_encroachment": len(ref_enc),
            "n_matched_lane_encroachment": e_match,
        })

    return result
