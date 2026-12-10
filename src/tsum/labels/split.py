"""[Track 1] Scenario-level train-fit / train-dev split and ROI-gate positive coverage check."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tsum.schema import (
    AV2_ATTRIBUTION,
    EXCLUDE_COLS,
    LABEL_COLS,
    LABEL_FRAMES,
    OBS_STEPS,
    T_CROSS_MAIN_MIN,
    roi_mask,
    validate_dataframe,
)

FIT_SHARDS: tuple[str, ...] = ("train-0", "train-1", "train-2")
DEV_SHARDS: tuple[str, ...] = ("train-3",)
LABELS_FILE = "labels_v0.3.1.csv"
FRAG_EXCLUDE_FILE = "excludes/track_fragment_라벨분.csv"
FRAGMENT_CATEGORY = 0
# 관측 2초(OBS_STEPS)가 확보되는 첫 판정 시점
FIRST_TC = OBS_STEPS - 1
_KEY = ["seq_id", "track_id"]


def _shard_seq_ids(shard_dir: Path) -> list[str]:
    return pd.read_parquet(shard_dir / "seq_ids.parquet")["seq_id"].astype(str).tolist()


def _drop_keys(df: pd.DataFrame, keys: Iterable[tuple[str, str]]) -> pd.DataFrame:
    keys = set(keys)
    if df.empty or not keys:
        return df
    idx = pd.MultiIndex.from_frame(df[_KEY].astype(str))
    return df[~idx.isin(list(keys))]


def positive_cut_in_events(labels: pd.DataFrame, exclude_keys: Iterable[tuple[str, str]] = ()) -> pd.DataFrame:
    """`cut_in` events of tracks that are neither `cut_in_ambiguous` nor in `exclude_keys` (whole-track exclusion)."""
    validate_dataframe(labels, LABEL_COLS, "labels")
    labels = labels.astype({"seq_id": str, "track_id": str})
    ambiguous = set(map(tuple, labels.loc[labels["event_type"] == "cut_in_ambiguous", _KEY].values))
    cut = labels[labels["event_type"] == "cut_in"]
    return _drop_keys(cut, ambiguous | set(exclude_keys)).astype({"t_cross_idx": int}).reset_index(drop=True)


def _check_roi_coverage(shard_dir: Path, positives: pd.DataFrame) -> dict[str, object]:
    """Check every observed positive-window frame (`[t_cross-25, t_cross]`, `tc >= 19`) of non-fragment
    cut_in tracks against the ROI gate. Unmatched tracks and windows without observed frames are
    reported as `unverified` (they cannot be shown to be inside the gate)."""
    seq_ids = pd.read_parquet(shard_dir / "seq_ids.parquet").astype({"seq_id": str})
    tracks = pd.read_parquet(shard_dir / "track_ids.parquet").astype({"track_id": str})
    slots = tracks.merge(seq_ids, on="row")
    rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(shard_dir / "agent_meta.npy", mmap_mode="r")
    n_steps = rel_xy.shape[2]

    pos = positives[[*_KEY, "t_cross_idx"]].merge(slots, on=_KEY, how="left")
    unverified: list[dict[str, object]] = [
        {"seq_id": r.seq_id, "track_id": r.track_id, "t_cross_idx": int(r.t_cross_idx),
         "reason": "track_not_in_cache"}
        for r in pos[pos["row"].isna()].itertuples(index=False)
    ]
    pos = pos.dropna(subset=["row"]).astype({"row": int, "slot": int})

    n_windows = n_frames = n_frag = 0
    outside: list[dict[str, object]] = []
    for r in pos.itertuples(index=False):
        if int(agent_meta[r.row, r.slot, 1]) == FRAGMENT_CATEGORY:
            n_frag += 1
            continue
        lo = max(int(r.t_cross_idx) - LABEL_FRAMES, FIRST_TC)
        hi = min(int(r.t_cross_idx), n_steps - 1)
        ts = np.arange(lo, hi + 1)
        v = np.asarray(valid[r.row, r.slot, ts], dtype=bool) if ts.size else np.zeros(0, bool)
        n_windows += 1
        if not v.any():
            unverified.append({"seq_id": r.seq_id, "track_id": r.track_id,
                               "t_cross_idx": int(r.t_cross_idx), "reason": "no_observed_frame"})
            continue
        xy = np.asarray(rel_xy[r.row, r.slot, ts], dtype=np.float64)
        inside = roi_mask(xy[:, 0], xy[:, 1], v)
        n_frames += int(v.sum())
        for t in ts[v & ~inside]:
            outside.append({
                "seq_id": r.seq_id, "track_id": r.track_id, "t_cross_idx": int(r.t_cross_idx),
                "timestep": int(t),
                "x": float(rel_xy[r.row, r.slot, t, 0]), "y": float(rel_xy[r.row, r.slot, t, 1]),
            })
    return {
        "n_positive_events": int(len(positives)),
        "n_positive_windows_checked": n_windows,
        "n_positive_frames_checked": n_frames,
        "n_fragment_events_skipped": n_frag,
        "n_frames_outside_roi": len(outside),
        "n_unverified_events": len(unverified),
        "outside": outside,
        "unverified": unverified,
    }


def _raise_if_failed(reports: dict[str, dict], report_path: Path, allow_unverified: bool) -> None:
    outside = [o for r in reports.values() for o in r["outside"]]
    unverified = [u for r in reports.values() for u in r["unverified"]]
    if outside:
        raise ValueError(
            f"Positive cut_in window outside ROI gate: {len(outside)} frame(s), e.g. {outside[0]} "
            f"(report: {report_path})")
    if unverified and not allow_unverified:
        raise ValueError(
            f"Positive cut_in window not verifiable against ROI gate: {len(unverified)} event(s), "
            f"e.g. {unverified[0]} (report: {report_path})")


def _write_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"attribution": AV2_ATTRIBUTION, **report}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _read_exclude_keys(paths: Sequence[Path]) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for p in paths:
        if not Path(p).is_file():
            continue
        ex = pd.read_csv(p, dtype={"seq_id": str, "track_id": str})
        validate_dataframe(ex, EXCLUDE_COLS, f"exclude {p}")
        keys |= set(zip(ex["seq_id"], ex["track_id"]))
    return keys


def check_roi_coverage(
    shard_dir: Path,
    labels_csv: Path,
    report_path: Path,
    exclude_csvs: Sequence[Path] = (),
    allow_unverified: bool = False,
) -> dict[str, object]:
    """ROI-gate coverage check for one shard (e.g. `mf_val` main result with its exclusion lists).

    Raises `ValueError` on any positive frame outside the gate, or on unverifiable positives unless
    `allow_unverified=True`. The JSON report is always written first.
    """
    labels = pd.read_csv(labels_csv, dtype={"seq_id": str, "track_id": str})
    cut = positive_cut_in_events(labels, _read_exclude_keys(exclude_csvs))
    ids = set(_shard_seq_ids(Path(shard_dir)))
    rep = _check_roi_coverage(Path(shard_dir), cut[cut["seq_id"].isin(ids)])
    report = {"shard": str(shard_dir), **rep,
              "passed": not rep["outside"] and (allow_unverified or not rep["unverified"])}
    _write_report(Path(report_path), report)
    _raise_if_failed({"shard": rep}, Path(report_path), allow_unverified)
    return report


def build_train_fit_dev_splits(
    cache_root: Path,
    labels_dir: Path,
    out_dir: Path,
    allow_unverified: bool = False,
) -> dict[str, Path]:
    """Write train-fit/train-dev scenario lists, the train-dev early-t_cross exclusion list and an
    ROI-coverage report.

    Raises `ValueError` if a `seq_id` appears in both splits, if any observed positive cut_in window
    frame (`[t_cross-25, t_cross]`, `tc >= 19`, non-fragment, non-ambiguous) lies outside the ROI gate,
    or (unless `allow_unverified=True`) if a positive cannot be checked against the cache.
    """
    cache_root, labels_dir, out_dir = Path(cache_root), Path(labels_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fit_by_shard = {s: _shard_seq_ids(cache_root / s) for s in FIT_SHARDS}
    dev_by_shard = {s: _shard_seq_ids(cache_root / s) for s in DEV_SHARDS}
    fit_ids = sorted({x for v in fit_by_shard.values() for x in v})
    dev_ids = sorted({x for v in dev_by_shard.values() for x in v})
    overlap = set(fit_ids) & set(dev_ids)
    if overlap:
        raise ValueError(f"train-fit/train-dev scenario leakage: {sorted(overlap)[:10]} ...")

    labels = pd.read_csv(labels_dir / LABELS_FILE, dtype={"seq_id": str, "track_id": str})
    frag_keys = _read_exclude_keys([labels_dir / FRAG_EXCLUDE_FILE])
    cut = positive_cut_in_events(labels, frag_keys)

    fit_set, dev_set = set(fit_ids), set(dev_ids)
    dev_early = cut[cut["seq_id"].isin(dev_set) & (cut["t_cross_idx"] < T_CROSS_MAIN_MIN)]
    dev_early = dev_early.assign(reason="t_cross_lt_44").drop_duplicates(_KEY)

    shard_reports: dict[str, dict] = {}
    for shard, ids in {**fit_by_shard, **dev_by_shard}.items():
        shard_reports[shard] = _check_roi_coverage(cache_root / shard, cut[cut["seq_id"].isin(set(ids))])

    paths = {
        "fit_seqs": out_dir / "train_fit_seqs.txt",
        "dev_seqs": out_dir / "train_dev_seqs.txt",
        "dev_exclude_early": out_dir / "train_dev_t_cross_44미만.csv",
        "roi_coverage_report": out_dir / "roi_coverage_report.json",
    }
    paths["fit_seqs"].write_text("\n".join(fit_ids) + "\n", encoding="utf-8")
    paths["dev_seqs"].write_text("\n".join(dev_ids) + "\n", encoding="utf-8")
    dev_early.sort_values(_KEY).to_csv(paths["dev_exclude_early"], columns=list(EXCLUDE_COLS), index=False)
    any_outside = any(r["outside"] for r in shard_reports.values())
    any_unverified = any(r["unverified"] for r in shard_reports.values())
    _write_report(paths["roi_coverage_report"], {
        "n_fit_scenarios": len(fit_ids),
        "n_dev_scenarios": len(dev_ids),
        "n_fit_cut_in": int(cut["seq_id"].isin(fit_set).sum()),
        "n_fit_cut_in_t_cross_lt_44": int((cut["seq_id"].isin(fit_set) & (cut["t_cross_idx"] < T_CROSS_MAIN_MIN)).sum()),
        "n_dev_cut_in": int(cut["seq_id"].isin(dev_set).sum()),
        "n_dev_excluded_early": int(len(dev_early)),
        "n_fragment_label_tracks_excluded": len(frag_keys),
        "shards": shard_reports,
        "passed": not any_outside and (allow_unverified or not any_unverified),
    })
    _raise_if_failed(shard_reports, paths["roi_coverage_report"], allow_unverified)
    return paths
