"""Error and success case taxonomy across M3 and M6 predictions (Track 1)."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from tsum.schema import (
    CURVE_DEG,
    CURVE_STEPS,
    ERROR_CASE_COLS,
    ERROR_TAXONOMY_COLS,
    LABEL_FRAMES,
    T_CROSS_MAIN_MIN,
    validate_dataframe,
)

_INT_WITH_ZERO_DECIMALS = re.compile(r"^(-?\d+)(?:\.0+)?$")


def _normalize_id(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    return m.group(1) if m else s


def _normalize_series_fast(series: pd.Series) -> pd.Series:
    uniq = {v: _normalize_id(v) for v in series.unique()}
    return series.map(uniq)


def _curve_seq_set(shard_dir: Path, chunk: int = 4096) -> set[str]:
    seq_df = pd.read_parquet(shard_dir / "seq_ids.parquet")
    ego_pose = np.load(shard_dir / "ego_pose.npy", mmap_mode="r")
    n_seq, n_steps, _ = ego_pose.shape
    is_curve = np.zeros(n_seq, dtype=bool)
    for lo in range(0, n_seq, chunk):
        hi = min(n_seq, lo + chunk)
        heading = np.unwrap(np.asarray(ego_pose[lo:hi, :, 2], dtype=np.float64), axis=1)
        if n_steps > CURVE_STEPS:
            turn_deg = np.degrees(np.abs(heading[:, CURVE_STEPS:] - heading[:, :-CURVE_STEPS]).max(axis=1))
        else:
            turn_deg = np.degrees(np.abs(heading[:, -1] - heading[:, 0]))
        is_curve[lo:hi] = turn_deg >= CURVE_DEG
    seqs = _normalize_series_fast(seq_df["seq_id"])
    return set(seqs.loc[is_curve].tolist())


def _fragment_key_set(shard_dir: Path) -> set[tuple[str, str]]:
    agent_meta = np.load(shard_dir / "agent_meta.npy", mmap_mode="r")
    seq_df = pd.read_parquet(shard_dir / "seq_ids.parquet")
    trk_df = pd.read_parquet(shard_dir / "track_ids.parquet")
    row_to_seq = dict(zip(seq_df["row"].astype(np.int64), _normalize_series_fast(seq_df["seq_id"])))
    rows = trk_df["row"].to_numpy(dtype=np.int64)
    slots = trk_df["slot"].to_numpy(dtype=np.int64)
    is_frag = np.asarray(agent_meta[rows, slots, 1], dtype=np.int64) == 0
    if not is_frag.any():
        return set()
    tids = _normalize_series_fast(trk_df.loc[is_frag, "track_id"])
    return {(row_to_seq[int(r)], t) for r, t in zip(rows[is_frag].tolist(), tids.tolist())}


def _alarm_episodes(timesteps: list[int]) -> list[tuple[int, int]]:
    if not timesteps:
        return []
    ts = sorted(set(timesteps))
    eps: list[tuple[int, int]] = []
    start = prev = ts[0]
    for t in ts[1:]:
        if t == prev + 1:
            prev = t
        else:
            eps.append((start, prev))
            start = prev = t
    eps.append((start, prev))
    return eps


def _load_positive_alarm_map(
    alarm_csv: Path,
    excluded_keys: set[tuple[str, str]],
    name: str,
) -> dict[tuple[str, str], list[int]]:
    df = pd.read_csv(
        alarm_csv,
        usecols=["seq_id", "track_id", "timestep", "alarm"],
        dtype={"seq_id": str, "track_id": str},
    )
    validate_dataframe(df, ("seq_id", "track_id", "timestep", "alarm"), name)
    alarm_num = pd.to_numeric(df["alarm"], errors="coerce").fillna(0)
    pos = df.loc[alarm_num > 0.5]
    if pos.empty:
        return {}
    seqs = _normalize_series_fast(pos["seq_id"]).tolist()
    tids = _normalize_series_fast(pos["track_id"]).tolist()
    steps = pd.to_numeric(pos["timestep"], errors="raise").astype(np.int64).tolist()
    out: dict[tuple[str, str], list[int]] = defaultdict(list)
    for s, t, step in zip(seqs, tids, steps):
        key = (s, t)
        if key not in excluded_keys:
            out[key].append(int(step))
    return out


def _load_m6_probs(
    prob_parquet: Path,
    target_keys: set[tuple[str, str]],
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    if not target_keys:
        return {}
    df = pd.read_parquet(prob_parquet)
    prob_col = "prob" if "prob" in df.columns else ("m6a_prob" if "m6a_prob" in df.columns else "prob")
    validate_dataframe(df, ("seq_id", "track_id", "timestep", prob_col), "m6_prob_parquet")
    target_seqs = {s for s, _ in target_keys}
    df = df.assign(seq_id=_normalize_series_fast(df["seq_id"]))
    df = df.loc[df["seq_id"].isin(target_seqs)]
    if df.empty:
        return {}
    df = df.assign(
        track_id=_normalize_series_fast(df["track_id"]),
        timestep=pd.to_numeric(df["timestep"], errors="raise").astype(np.int64),
        prob=pd.to_numeric(df[prob_col], errors="coerce").fillna(0.0).astype(np.float64),
    )
    out: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for (s, t), grp in df.groupby(["seq_id", "track_id"], sort=False):
        key = (str(s), str(t))
        if key in target_keys:
            out[key] = (grp["timestep"].to_numpy(dtype=np.int64), grp["prob"].to_numpy(dtype=np.float64))
    return out


def _max_prob_in_window(
    prob_map: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    key: tuple[str, str],
    lo: int,
    hi: int,
) -> float:
    entry = prob_map.get(key)
    if entry is None:
        return 0.0
    ts, probs = entry
    sel = probs[(ts >= lo) & (ts <= hi)]
    if sel.size > 0 and np.isfinite(sel).any():
        return float(np.nanmax(sel))
    if probs.size > 0 and np.isfinite(probs).any():
        return float(np.nanmax(probs))
    return 0.0


def _overlaps(a0: int, a1: int, b0: int, b1: int) -> bool:
    return a0 <= b1 and a1 >= b0


def classify_error_and_success_cases(
    shard_path: Path,
    labels_csv: Path,
    hardneg_csv: Path,
    m3_alarm_csv: Path,
    m6_alarm_csv: Path,
    m6_prob_parquet: Path,
    out_tables_dir: Path,
    *,
    exclude_csvs: list[Path] | None = None,
    t_cross_min: int = T_CROSS_MAIN_MIN,
    exclude_fragments: bool = True,
) -> tuple[Path, Path]:
    """Classify M3 vs M6 successes/failures and emit `error_taxonomy.csv` and `error_cases.csv`."""
    shard_dir = Path(shard_path)
    out_dir = Path(out_tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    curve_seqs = _curve_seq_set(shard_dir)
    excluded_keys: set[tuple[str, str]] = set()
    if exclude_fragments:
        excluded_keys |= _fragment_key_set(shard_dir)
    for p in exclude_csvs or ():
        path = Path(p)
        if not path.is_file():
            continue
        ex_df = pd.read_csv(path, dtype={"seq_id": str, "track_id": str})
        validate_dataframe(ex_df, ("seq_id", "track_id"), f"exclude_csv({path.name})")
        for s, t in zip(_normalize_series_fast(ex_df["seq_id"]), _normalize_series_fast(ex_df["track_id"])):
            excluded_keys.add((s, t))

    lbl_df = pd.read_csv(labels_csv, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(lbl_df, ("seq_id", "track_id", "event_type", "t_start_idx", "t_cross_idx"), "labels_csv")
    lbl_df = lbl_df.assign(
        seq_id=_normalize_series_fast(lbl_df["seq_id"]),
        track_id=_normalize_series_fast(lbl_df["track_id"]),
        event_type=lbl_df["event_type"].astype(str).str.strip(),
        t_start_idx=pd.to_numeric(lbl_df["t_start_idx"], errors="coerce"),
        t_cross_idx=pd.to_numeric(lbl_df["t_cross_idx"], errors="coerce"),
    )
    for rec in lbl_df[lbl_df["event_type"] == "cut_in_ambiguous"].itertuples(index=False):
        excluded_keys.add((rec.seq_id, rec.track_id))

    all_cutins = lbl_df[lbl_df["event_type"] == "cut_in"]
    pos_events: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    early_tracks: set[tuple[str, str]] = set()
    main_tracks: set[tuple[str, str]] = set()
    for rec in all_cutins.itertuples(index=False):
        key = (rec.seq_id, rec.track_id)
        if key in excluded_keys or pd.isna(rec.t_cross_idx):
            continue
        t_cross = int(rec.t_cross_idx)
        t_start = int(rec.t_start_idx) if pd.notna(rec.t_start_idx) else t_cross - LABEL_FRAMES
        if t_cross < t_cross_min:
            early_tracks.add(key)
        else:
            main_tracks.add(key)
            pos_events[key].append((t_start, t_cross))
    excluded_keys |= early_tracks - main_tracks

    hardneg_map: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    if hardneg_csv is not None and Path(hardneg_csv).is_file():
        hn_df = pd.read_csv(hardneg_csv, dtype={"seq_id": str, "track_id": str})
        validate_dataframe(hn_df, ("seq_id", "track_id", "t_cross_idx", "reason"), "hardneg_csv")
        hn_df = hn_df.assign(
            seq_id=_normalize_series_fast(hn_df["seq_id"]),
            track_id=_normalize_series_fast(hn_df["track_id"]),
            t_cross_idx=pd.to_numeric(hn_df["t_cross_idx"], errors="raise").astype(int),
            reason=hn_df["reason"].fillna("unspecified").astype(str).str.strip(),
        )
        for rec in hn_df.itertuples(index=False):
            key = (rec.seq_id, rec.track_id)
            if key not in excluded_keys:
                hardneg_map[key].append((rec.t_cross_idx - LABEL_FRAMES, rec.t_cross_idx, rec.reason))

    m3_map = _load_positive_alarm_map(Path(m3_alarm_csv), excluded_keys, "m3_alarm_csv")
    m6_map = _load_positive_alarm_map(Path(m6_alarm_csv), excluded_keys, "m6_alarm_csv")
    m3_eps = {k: _alarm_episodes(ts) for k, ts in m3_map.items()}
    m6_eps = {k: _alarm_episodes(ts) for k, ts in m6_map.items()}

    case_keys = set(pos_events) | set(m3_eps) | set(m6_eps)
    prob_map = _load_m6_probs(Path(m6_prob_parquet), case_keys)

    counts: dict[tuple[str, str], int] = defaultdict(int)
    totals = {"m3_curve_fp": 0, "m3_hardneg_straight": 0, "m3_hardneg_curve": 0, "pos_straight": 0, "pos_curve": 0, "m6_fp_straight": 0, "m6_fp_curve": 0}
    raw_cases: dict[str, dict[tuple[str, str], tuple[tuple[Any, ...], dict[str, Any]]]] = defaultdict(dict)

    def record_case(ctype: str, key: tuple[str, str], sort_key: tuple[Any, ...], payload: dict[str, Any]) -> None:
        prev = raw_cases[ctype].get(key)
        if prev is None or sort_key < prev[0]:
            raw_cases[ctype][key] = (sort_key, payload)

    # 1. M3 false alarms -> blocked in curves / hard negatives
    for key, eps in m3_eps.items():
        evs = pos_events.get(key, [])
        hns = hardneg_map.get(key, [])
        m6_track_eps = m6_eps.get(key, [])
        m3_total = len(m3_map[key])
        subset = "curve" if key[0] in curve_seqs else "straight"

        for s, e in eps:
            if any(_overlaps(s, e, ts, tc) for ts, tc in evs):
                continue
            m6_blocked_ep = not any(_overlaps(s, e, ms, me) for ms, me in m6_track_eps)
            if subset == "curve":
                totals["m3_curve_fp"] += 1
                if m6_blocked_ep:
                    counts[("curve_fp_blocked", "curve")] += 1
                    pmax = _max_prob_in_window(prob_map, key, s, e)
                    record_case(
                        "curve_fp_blocked",
                        key,
                        (-m3_total, pmax, key[0], key[1]),
                        {
                            "case_type": "curve_fp_blocked",
                            "seq_id": key[0],
                            "track_id": key[1],
                            "t_cross_idx": None,
                            "m3_alarm_count": m3_total,
                            "m6_max_prob": round(pmax, 4),
                            "note": f"m3_ep=[{s},{e}]",
                        },
                    )
            hn_hits = [(hs, he, why) for hs, he, why in hns if _overlaps(s, e, hs, he)]
            if hn_hits:
                totals[f"m3_hardneg_{subset}"] += 1
                hs, he, why = sorted(hn_hits, key=lambda x: (0 if x[2] == "lane_encroachment" else 1, x[1]))[0]
                if not any(_overlaps(hs, he, ms, me) for ms, me in m6_track_eps):
                    counts[("hardneg_fp_blocked", subset)] += 1
                    pmax = _max_prob_in_window(prob_map, key, hs, he)
                    prio = 0 if why == "lane_encroachment" else 1
                    record_case(
                        "hardneg_fp_blocked",
                        key,
                        (prio, -m3_total, pmax, key[0], key[1]),
                        {
                            "case_type": "hardneg_fp_blocked",
                            "seq_id": key[0],
                            "track_id": key[1],
                            "t_cross_idx": he,
                            "m3_alarm_count": m3_total,
                            "m6_max_prob": round(pmax, 4),
                            "note": f"reason={why}; m3_ep=[{s},{e}]",
                        },
                    )

    # 2. M6 remaining false alarms (curve & straight)
    for key, eps in m6_eps.items():
        evs = pos_events.get(key, [])
        hns = hardneg_map.get(key, [])
        m3_total = len(m3_map.get(key, []))
        is_curve = key[0] in curve_seqs
        ctype = "remaining_fp_curve" if is_curve else "remaining_fp_straight"
        subset = "curve" if is_curve else "straight"
        for s, e in eps:
            if any(_overlaps(s, e, ts, tc) for ts, tc in evs):
                continue
            totals[f"m6_fp_{subset}"] += 1
            counts[(ctype, subset)] += 1
            pmax = _max_prob_in_window(prob_map, key, s, e)
            hn_match = [he for hs, he, _ in hns if _overlaps(s, e, hs, he)]
            t_cross_val = hn_match[0] if hn_match else None
            record_case(
                ctype,
                key,
                (-pmax, -(e - s + 1), key[0], key[1]),
                {
                    "case_type": ctype,
                    "seq_id": key[0],
                    "track_id": key[1],
                    "t_cross_idx": t_cross_val,
                    "m3_alarm_count": m3_total,
                    "m6_max_prob": round(pmax, 4),
                    "note": f"m6_ep=[{s},{e}]",
                },
            )

    # 3. M6 missed cut-ins (FN)
    for key, evs in pos_events.items():
        subset = "curve" if key[0] in curve_seqs else "straight"
        m6_ts = m6_map.get(key, [])
        m3_ts = m3_map.get(key, [])
        m3_total = len(m3_ts)
        for ts, tc in evs:
            totals[f"pos_{subset}"] += 1
            if any(ts <= t <= tc for t in m6_ts):
                continue
            counts[("missed_cutin_fn", subset)] += 1
            pmax = _max_prob_in_window(prob_map, key, ts, tc)
            m3_caught = 1 if any(ts <= t <= tc for t in m3_ts) else 0
            record_case(
                "missed_cutin_fn",
                key,
                (-m3_caught, pmax, key[0], key[1]),
                {
                    "case_type": "missed_cutin_fn",
                    "seq_id": key[0],
                    "track_id": key[1],
                    "t_cross_idx": tc,
                    "m3_alarm_count": m3_total,
                    "m6_max_prob": round(pmax, 4),
                    "note": f"m3_caught={m3_caught}; window=[{ts},{tc}]",
                },
            )

    denom_map = {
        ("curve_fp_blocked", "curve"): totals["m3_curve_fp"],
        ("hardneg_fp_blocked", "straight"): totals["m3_hardneg_straight"],
        ("hardneg_fp_blocked", "curve"): totals["m3_hardneg_curve"],
        ("missed_cutin_fn", "straight"): totals["pos_straight"],
        ("missed_cutin_fn", "curve"): totals["pos_curve"],
        ("remaining_fp_curve", "curve"): totals["m6_fp_curve"],
        ("remaining_fp_straight", "straight"): totals["m6_fp_straight"],
    }
    tax_rows = []
    for (cat, subset), denom in denom_map.items():
        cnt = counts[(cat, subset)]
        share = round(100.0 * cnt / denom, 2) if denom > 0 else 0.0
        tax_rows.append({"category": cat, "subset": subset, "count": cnt, "share_pct": share})

    case_rows: list[dict[str, Any]] = []
    for ctype in ("curve_fp_blocked", "hardneg_fp_blocked", "missed_cutin_fn", "remaining_fp_curve", "remaining_fp_straight"):
        items = sorted(raw_cases[ctype].values(), key=lambda x: x[0])
        case_rows.extend(item[1] for item in items)

    tax_path = out_dir / "error_taxonomy.csv"
    cases_path = out_dir / "error_cases.csv"
    pd.DataFrame(tax_rows, columns=list(ERROR_TAXONOMY_COLS)).to_csv(tax_path, index=False)
    pd.DataFrame(case_rows, columns=list(ERROR_CASE_COLS)).to_csv(cases_path, index=False)
    return tax_path, cases_path
