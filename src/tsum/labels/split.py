"""Event-level ROI coverage gate and disjoint train-fit / train-dev scenario splitting (Track 1)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

import numpy as np
import pandas as pd

from tsum.schema import (
    EXCLUDE_COLS,
    LABEL_COLS,
    LABEL_FRAMES,
    OBS_STEPS,
    ROI_X_MAX,
    ROI_X_MIN,
    ROI_Y_ABS,
    T_CROSS_MAIN_MIN,
    bev_obs_mask,
    roi_mask,
    validate_dataframe,
)

_INT_WITH_ZERO_DECIMALS = re.compile(r"^(-?\d+)(?:\.0+)?$")
_MIN_OBS_COUNT = 10


def _normalize_id(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    return m.group(1) if m else s


def _nfc_or_nfd(parent: Path, name: str) -> Path | None:
    for form in ("NFC", "NFD"):
        cand = parent / unicodedata.normalize(form, name)
        if cand.is_file():
            return cand
    return None


def _load_excluded_keys(exclude_csvs: list[Path] | None) -> set[tuple[str, str]]:
    excluded: set[tuple[str, str]] = set()
    for p in exclude_csvs or ():
        path = Path(p)
        if not path.is_file():
            continue
        df = pd.read_csv(path, dtype={"seq_id": str, "track_id": str})
        validate_dataframe(df, ("seq_id", "track_id"), f"exclude_csv({path.name})")
        for s, t in zip(df["seq_id"], df["track_id"]):
            excluded.add((_normalize_id(s), _normalize_id(t)))
    return excluded


def check_roi_coverage(
    shard_path: Path,
    labels_csv: Path,
    out_json: Path,
    *,
    exclude_csvs: list[Path] | None = None,
    roi_cfg: dict[str, Any] | None = None,
    enforce: bool = True,
) -> dict[str, object]:
    """Check event-level and frame-level ROI coverage for non-fragment cut-in events in a shard."""
    shard_dir = Path(shard_path)
    out_json = Path(out_json)
    cfg = roi_cfg or {}
    x_min = float(cfg.get("x_min", ROI_X_MIN))
    x_max = float(cfg.get("x_max", ROI_X_MAX))
    y_abs = float(cfg.get("y_abs", ROI_Y_ABS))

    seq_df = pd.read_parquet(shard_dir / "seq_ids.parquet")
    trk_df = pd.read_parquet(shard_dir / "track_ids.parquet")
    rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(shard_dir / "agent_meta.npy", mmap_mode="r")
    n_steps = int(rel_xy.shape[2])

    seq_to_row = {_normalize_id(s): int(r) for r, s in zip(seq_df["row"], seq_df["seq_id"])}
    slot_lookup = {
        (int(r), _normalize_id(t)): int(s)
        for r, s, t in zip(trk_df["row"], trk_df["slot"], trk_df["track_id"])
    }

    lbl_df = pd.read_csv(labels_csv, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(lbl_df, ("seq_id", "track_id", "event_type", "t_cross_idx"), "labels_csv")
    excluded = _load_excluded_keys(exclude_csvs)

    n_events = 0
    n_bev_eligible_events = 0
    n_covered_events = 0
    n_fragment_skipped = 0
    total_window_frames = 0
    total_bev_valid_frames = 0
    covered_roi_frames = 0
    bev_ineligible_events: list[dict[str, object]] = []
    uncovered_events: list[dict[str, object]] = []

    cutins = lbl_df[lbl_df["event_type"].astype(str).str.strip() == "cut_in"].copy()
    cutins["t_cross_idx"] = pd.to_numeric(cutins["t_cross_idx"], errors="raise").astype(int)
    for row_rec in cutins.itertuples(index=False):
        sid = _normalize_id(row_rec.seq_id)
        if sid not in seq_to_row:
            continue
        tid = _normalize_id(row_rec.track_id)
        if (sid, tid) in excluded:
            continue
        s_row = seq_to_row[sid]
        slot = slot_lookup.get((s_row, tid))
        if slot is not None and int(agent_meta[s_row, slot, 1]) == 0:
            n_fragment_skipped += 1
            continue

        t_cross = int(row_rec.t_cross_idx)
        n_events += 1
        if slot is None:
            bev_ineligible_events.append({"seq_id": sid, "track_id": tid, "t_cross_idx": t_cross, "reason": "not_in_cache"})
            continue

        lo = max(OBS_STEPS - 1, t_cross - LABEL_FRAMES)
        hi = min(n_steps - 1, t_cross)
        if hi < lo:
            bev_ineligible_events.append({"seq_id": sid, "track_id": tid, "t_cross_idx": t_cross, "reason": "no_window_steps"})
            continue

        event_bev_hits = 0
        event_roi_hits = 0
        for tc in range(lo, hi + 1):
            total_window_frames += 1
            obs_xy = np.asarray(rel_xy[s_row, slot, tc - OBS_STEPS + 1 : tc + 1], dtype=np.float64)
            obs_val = np.asarray(valid[s_row, slot, tc - OBS_STEPS + 1 : tc + 1], dtype=bool)
            bev_ok = bev_obs_mask(obs_xy, obs_val)
            if not bool(bev_ok[-1]) or int(bev_ok.sum()) < _MIN_OBS_COUNT:
                continue
            total_bev_valid_frames += 1
            event_bev_hits += 1
            in_roi = bool(
                roi_mask(
                    rel_xy[s_row, slot, tc, 0],
                    rel_xy[s_row, slot, tc, 1],
                    valid[s_row, slot, tc],
                    x_min=x_min,
                    x_max=x_max,
                    y_abs=y_abs,
                )
            )
            if in_roi:
                covered_roi_frames += 1
                event_roi_hits += 1

        if event_bev_hits == 0:
            bev_ineligible_events.append({"seq_id": sid, "track_id": tid, "t_cross_idx": t_cross, "reason": "lt_10_bev_obs"})
            continue

        n_bev_eligible_events += 1
        if event_roi_hits >= 1:
            n_covered_events += 1
        else:
            uncovered_events.append({"seq_id": sid, "track_id": tid, "t_cross_idx": t_cross})

    report: dict[str, object] = {
        "shard": str(shard_dir),
        "roi_cfg": {"x_min": x_min, "x_max": x_max, "y_abs": y_abs},
        "n_events": n_events,
        "n_bev_eligible_events": n_bev_eligible_events,
        "n_covered_events": n_covered_events,
        "n_bev_ineligible_events": len(bev_ineligible_events),
        "n_fragment_skipped": n_fragment_skipped,
        "event_coverage": float(n_covered_events / n_bev_eligible_events) if n_bev_eligible_events > 0 else 1.0,
        "raw_event_coverage": float(n_covered_events / n_events) if n_events > 0 else 1.0,
        "total_window_frames": total_window_frames,
        "total_bev_valid_frames": total_bev_valid_frames,
        "covered_roi_frames": covered_roi_frames,
        "frame_coverage": float(covered_roi_frames / total_window_frames) if total_window_frames > 0 else 1.0,
        "bev_frame_coverage": float(covered_roi_frames / total_bev_valid_frames) if total_bev_valid_frames > 0 else 1.0,
        "bev_ineligible_events": bev_ineligible_events,
        "uncovered_events": uncovered_events,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if enforce and uncovered_events:
        raise ValueError(f"Positive cut_in event outside ROI gate: {uncovered_events[:5]}")
    return report


def _read_shard_seqs(shard_dir: Path) -> list[str]:
    seq_df = pd.read_parquet(shard_dir / "seq_ids.parquet")
    return sorted({_normalize_id(s) for s in seq_df["seq_id"]})


def build_train_fit_dev_splits(
    cache_root: Path,
    labels_dir: Path,
    out_dir: Path,
    *,
    roi_cfg: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Create disjoint train-fit (train-0..2) and train-dev (train-3) splits and enforce ROI coverage."""
    cache_root = Path(cache_root)
    labels_dir = Path(labels_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fit_shards = ("train-0", "train-1", "train-2")
    dev_shard = "train-3"

    fit_set: set[str] = set()
    for name in fit_shards:
        fit_set.update(_read_shard_seqs(cache_root / name))
    dev_seqs = _read_shard_seqs(cache_root / dev_shard)
    dev_set = set(dev_seqs)
    overlap = fit_set & dev_set
    if overlap:
        raise ValueError(f"train-0..2 and train-3 seq_ids must be disjoint; overlap={sorted(overlap)[:5]}")
    fit_seqs = sorted(fit_set)

    fit_seqs_path = out_dir / "fit_seqs.txt"
    dev_seqs_path = out_dir / "dev_seqs.txt"
    fit_seqs_path.write_text("\n".join(fit_seqs) + ("\n" if fit_seqs else ""), encoding="utf-8")
    dev_seqs_path.write_text("\n".join(dev_seqs) + ("\n" if dev_seqs else ""), encoding="utf-8")

    labels_csv = labels_dir / "labels_v0.3.1.csv"
    lbl_df = pd.read_csv(labels_csv, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(lbl_df, LABEL_COLS, "labels_v0.3.1.csv")
    lbl_norm = lbl_df.assign(
        seq_id=lbl_df["seq_id"].map(_normalize_id),
        track_id=lbl_df["track_id"].map(_normalize_id),
        t_cross_idx=pd.to_numeric(lbl_df["t_cross_idx"], errors="raise").astype(int),
    )
    early_dev = lbl_norm[
        lbl_norm["seq_id"].isin(dev_set)
        & (lbl_norm["event_type"].astype(str).str.strip() == "cut_in")
        & (lbl_norm["t_cross_idx"] < T_CROSS_MAIN_MIN)
    ][["seq_id", "track_id"]].drop_duplicates().sort_values(["seq_id", "track_id"])
    dev_early_path = out_dir / "dev_exclude_early.csv"
    early_dev.assign(reason="t_cross_lt_44")[list(EXCLUDE_COLS)].to_csv(dev_early_path, index=False)

    frag_csv = _nfc_or_nfd(labels_dir / "excludes", "track_fragment_라벨분.csv")
    exclude_csvs = [frag_csv] if frag_csv is not None else []

    per_shard: dict[str, dict[str, object]] = {}
    tot_ev = tot_elig = tot_inelig = tot_cov = tot_win = tot_bev = tot_roi = 0
    for name in (*fit_shards, dev_shard):
        rep = check_roi_coverage(
            cache_root / name,
            labels_csv,
            out_dir / f"roi_coverage_{name}.json",
            exclude_csvs=exclude_csvs,
            roi_cfg=roi_cfg,
            enforce=True,
        )
        per_shard[name] = rep
        tot_ev += int(rep["n_events"])  # type: ignore[arg-type]
        tot_elig += int(rep["n_bev_eligible_events"])  # type: ignore[arg-type]
        tot_inelig += int(rep["n_bev_ineligible_events"])  # type: ignore[arg-type]
        tot_cov += int(rep["n_covered_events"])  # type: ignore[arg-type]
        tot_win += int(rep["total_window_frames"])  # type: ignore[arg-type]
        tot_bev += int(rep["total_bev_valid_frames"])  # type: ignore[arg-type]
        tot_roi += int(rep["covered_roi_frames"])  # type: ignore[arg-type]

    report_path = out_dir / "roi_coverage_report.json"
    summary = {
        "n_events": tot_ev,
        "n_bev_eligible_events": tot_elig,
        "n_bev_ineligible_events": tot_inelig,
        "n_covered_events": tot_cov,
        "event_coverage": float(tot_cov / tot_elig) if tot_elig > 0 else 1.0,
        "raw_event_coverage": float(tot_cov / tot_ev) if tot_ev > 0 else 1.0,
        "total_window_frames": tot_win,
        "total_bev_valid_frames": tot_bev,
        "covered_roi_frames": tot_roi,
        "frame_coverage": float(tot_roi / tot_win) if tot_win > 0 else 1.0,
        "bev_frame_coverage": float(tot_roi / tot_bev) if tot_bev > 0 else 1.0,
        "per_shard": per_shard,
    }
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "fit_seqs": fit_seqs_path,
        "dev_seqs": dev_seqs_path,
        "dev_exclude_early": dev_early_path,
        "roi_coverage_report": report_path,
    }
