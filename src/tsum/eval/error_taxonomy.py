"""[Track 1] Final mf_val error taxonomy (M3 vs M6) and representative case list."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from tsum.schema import (
    ERROR_CASE_COLS,
    ERROR_TAXONOMY_COLS,
    EXCLUDE_COLS,
    HARDNEG_COLS,
    HZ,
    LABEL_COLS,
    LABEL_FRAMES,
    T_CROSS_MAIN_MIN,
    validate_dataframe,
)

# 곡선 장면: 장면 안 임의의 5초 구간에서 자차 방향 변화 >= 5도
CURVE_WINDOW_STEPS: int = int(5 * HZ)
CURVE_HEADING_DEG: float = 5.0
N_CASES_PER_CATEGORY: int = 5
FRAGMENT_CATEGORY: int = 0

CATEGORIES: tuple[str, ...] = (
    "curve_fp_blocked",
    "hardneg_fp_blocked",
    "missed_cutin_fn",
    "remaining_fp_curve",
    "remaining_fp_straight",
)
_KEY = ["seq_id", "track_id"]
_FRAME_KEY = ["seq_id", "track_id", "timestep"]
_ID_RE = r"^(-?\d+)(?:\.0+)?$"


def _norm_ids(s: pd.Series) -> pd.Series:
    """metrics.py `normalize_id`: strip, and `"42.0"` -> `"42"`."""
    s = s.astype(str).str.strip()
    return s.str.replace(_ID_RE, r"\1", regex=True)


def curve_scene_flags(shard_path: Path) -> dict[str, bool]:
    """Return `{seq_id: is_curve}`; a scene is curved if ego heading changes >= 5 deg within any 5 s."""
    seq_ids = pd.read_parquet(Path(shard_path) / "seq_ids.parquet").astype({"seq_id": str})
    ego = np.load(Path(shard_path) / "ego_pose.npy", mmap_mode="r")
    heading = np.unwrap(np.asarray(ego[:, :, 2], dtype=np.float64), axis=1)
    w = min(CURVE_WINDOW_STEPS, heading.shape[1] - 1)
    change = np.abs(heading[:, w:] - heading[:, :-w]).max(axis=1)
    is_curve = np.degrees(change) >= CURVE_HEADING_DEG - 1e-9
    return {s: bool(is_curve[int(r)]) for r, s in zip(seq_ids["row"], seq_ids["seq_id"])}


def fragment_track_keys(shard_path: Path) -> set[tuple[str, str]]:
    """`(seq_id, track_id)` of `object_category == 0` slots in a cache shard."""
    shard_path = Path(shard_path)
    seq_ids = pd.read_parquet(shard_path / "seq_ids.parquet").astype({"seq_id": str})
    tracks = pd.read_parquet(shard_path / "track_ids.parquet").astype({"track_id": str})
    meta = np.load(shard_path / "agent_meta.npy", mmap_mode="r")
    cat = np.asarray(meta[tracks["row"].to_numpy(), tracks["slot"].to_numpy(), 1])
    frag = tracks[cat == FRAGMENT_CATEGORY].merge(seq_ids, on="row")
    return set(zip(frag["seq_id"], _norm_ids(frag["track_id"])))


def _read(path: Path, cols: Sequence[str], name: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(df, cols, name)
    df = df[list(cols)].copy()
    df["seq_id"] = _norm_ids(df["seq_id"])
    df["track_id"] = _norm_ids(df["track_id"])
    return df


def _read_pred(path: Path, value_col: str, name: str) -> pd.DataFrame:
    df = _read(path, [*_FRAME_KEY, value_col], name)
    df["timestep"] = df["timestep"].astype(int)
    if value_col == "alarm":
        df["alarm"] = df["alarm"].astype(int)
        if not df["alarm"].isin((0, 1)).all():
            raise ValueError(f"{name}: alarm must be 0 or 1")
    else:
        df[value_col] = df[value_col].astype(float)
    dup = df.duplicated(_FRAME_KEY)
    if dup.any():
        raise ValueError(f"{name}: duplicate prediction {df.loc[dup, _FRAME_KEY].iloc[0].tolist()}")
    return df


def _missing_frames(required: pd.DataFrame, present: pd.DataFrame) -> pd.DataFrame:
    m = required[_FRAME_KEY].merge(present[_FRAME_KEY], on=_FRAME_KEY, how="left", indicator=True)
    return m[m["_merge"] == "left_only"]


def alarm_episodes(pred: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive alarm frames per track into episodes `(seq_id, track_id, start, end, n_frames)`."""
    a = pred.loc[pred["alarm"].astype(int) == 1, _FRAME_KEY].astype({"timestep": int})
    if a.empty:
        return pd.DataFrame({"seq_id": pd.Series(dtype=str), "track_id": pd.Series(dtype=str),
                             "start": pd.Series(dtype=int), "end": pd.Series(dtype=int),
                             "n_frames": pd.Series(dtype=int)})
    a = a.sort_values(_FRAME_KEY).reset_index(drop=True)
    new_track = (a["seq_id"] != a["seq_id"].shift()) | (a["track_id"] != a["track_id"].shift())
    new_ep = new_track | (a["timestep"] != a["timestep"].shift() + 1)
    a["ep"] = new_ep.cumsum()
    return a.groupby("ep").agg(
        seq_id=("seq_id", "first"), track_id=("track_id", "first"),
        start=("timestep", "min"), end=("timestep", "max"), n_frames=("timestep", "size"),
    ).reset_index(drop=True)


def _overlap_pairs(eps: pd.DataFrame, wins: pd.DataFrame) -> pd.DataFrame:
    """(episode index, window row) pairs whose intervals overlap on the same track."""
    if eps.empty or wins.empty:
        return pd.DataFrame(columns=["index", *wins.columns])
    e = eps[[*_KEY, "start", "end"]].reset_index().merge(wins, on=_KEY)
    return e[(e["start"] <= e["w_end"]) & (e["end"] >= e["w_start"])]


def _overlaps(eps: pd.DataFrame, wins: pd.DataFrame) -> np.ndarray:
    hit = _overlap_pairs(eps, wins)["index"].unique()
    return eps.index.isin(hit)


def _drop_keys(df: pd.DataFrame, keys: set[tuple[str, str]]) -> pd.DataFrame:
    if df.empty or not keys:
        return df
    idx = pd.MultiIndex.from_frame(df[_KEY])
    return df[~idx.isin(list(keys))]


def classify_error_and_success_cases(
    shard_path: Path,
    labels_csv: Path,
    hardneg_csv: Path,
    m3_alarm_csv: Path,
    m6_alarm_csv: Path,
    m6_prob_parquet: Path,
    out_tables_dir: Path,
    exclude_csvs: Sequence[Path] = (),
    t_cross_min: int | None = T_CROSS_MAIN_MIN,
    exclude_fragments: bool = True,
    n_cases: int = N_CASES_PER_CATEGORY,
) -> tuple[Path, Path]:
    """Count the 5 error/success categories and write `error_taxonomy.csv` and `error_cases.csv`.

    - `curve_fp_blocked`: M3 false-alarm episode in a curve scene with no M6 alarm in it
      (episodes on hard negatives are counted under `hardneg_fp_blocked` instead).
    - `hardneg_fp_blocked`: M3 false-alarm episode overlapping a hard-negative window
      `[t_cross-25, t_cross]` with no M6 alarm in it.
    - `missed_cutin_fn`: cut_in event with no M6 alarm in `[t_start, t_cross]`.
    - `remaining_fp_curve` / `remaining_fp_straight`: M6 false-alarm episodes by scene type.

    Population defaults to the `main` result (metrics.py whole-track exclusion): tracks with a
    `cut_in_ambiguous` label, a `cut_in` with `t_cross < t_cross_min`, an `object_category == 0`
    slot in the shard, or listed in `exclude_csvs` are skipped. Every M3 prediction frame must also
    be present in the M6 alarm CSV and M6 probability table, otherwise `ValueError`.
    `share_pct` is relative to the category's denominator: all M3 FP episodes (blocked),
    all cut_in events (FN) or all M6 FP episodes (remaining).
    In `error_cases.csv`, `t_cross_idx` is the cut_in / overlapping hard-negative crossing frame and
    is left empty for false alarms without one (Track 5 `case_plots` then centres on the alarm).
    """
    curve = curve_scene_flags(shard_path)
    labels = _read(labels_csv, LABEL_COLS, "labels")
    hardneg = _read(hardneg_csv, HARDNEG_COLS, "hard_negatives").astype({"t_cross_idx": int})
    m3 = _read_pred(m3_alarm_csv, "alarm", "m3_alarm")
    m6 = _read_pred(m6_alarm_csv, "alarm", "m6_alarm")
    m6_prob = _read_pred(m6_prob_parquet, "prob", "m6_prob")

    for other, name in ((m6, "m6_alarm"), (m6_prob, "m6_prob")):
        miss = _missing_frames(m3, other)
        if not miss.empty:
            raise ValueError(
                f"{name} is missing {len(miss)} M3 evaluation frame(s), e.g. {miss.iloc[0][_FRAME_KEY].tolist()}")

    cut_all = labels[labels["event_type"] == "cut_in"].astype({"t_start_idx": int, "t_cross_idx": int})
    bad = cut_all[cut_all["t_start_idx"] != cut_all["t_cross_idx"] - LABEL_FRAMES]
    if not bad.empty:
        raise ValueError(f"labels: t_start_idx must equal t_cross_idx - {LABEL_FRAMES}: "
                         f"{bad.iloc[0][[*_KEY, 't_start_idx', 't_cross_idx']].tolist()}")

    excluded = set(map(tuple, labels.loc[labels["event_type"] == "cut_in_ambiguous", _KEY].values))
    if t_cross_min is not None:
        excluded |= set(map(tuple, cut_all.loc[cut_all["t_cross_idx"] < t_cross_min, _KEY].values))
    if exclude_fragments:
        excluded |= fragment_track_keys(shard_path)
    for p in exclude_csvs:
        ex = _read(p, EXCLUDE_COLS, f"exclude {p}")
        excluded |= set(map(tuple, ex[_KEY].values))

    events = _drop_keys(cut_all, excluded).reset_index(drop=True)
    ev_win = events[_KEY].assign(w_start=events["t_start_idx"], w_end=events["t_cross_idx"])
    hn_win = hardneg[_KEY].assign(w_start=hardneg["t_cross_idx"] - LABEL_FRAMES,
                                  w_end=hardneg["t_cross_idx"], hn_t_cross=hardneg["t_cross_idx"])

    m3_eps = _drop_keys(alarm_episodes(m3), excluded).reset_index(drop=True)
    m6_eps = _drop_keys(alarm_episodes(m6), excluded).reset_index(drop=True)
    m6_ep_win = m6_eps[_KEY].assign(w_start=m6_eps["start"], w_end=m6_eps["end"])

    def is_curve(df: pd.DataFrame) -> np.ndarray:
        return np.array([curve.get(s, False) for s in df["seq_id"]], dtype=bool)

    m3_fp = m3_eps[~_overlaps(m3_eps, ev_win)].reset_index(drop=True)
    hn_pairs = _overlap_pairs(m3_fp, hn_win)
    hn_t = hn_pairs.sort_values(["index", "hn_t_cross"]).drop_duplicates("index").set_index("index")["hn_t_cross"]
    m3_fp = m3_fp.assign(
        hardneg=m3_fp.index.isin(hn_t.index), curve=is_curve(m3_fp),
        m6_hit=_overlaps(m3_fp, m6_ep_win),
        t_cross=pd.Series(m3_fp.index.map(hn_t), index=m3_fp.index).astype("Int64"),
    )
    blocked = m3_fp[~m3_fp["m6_hit"]]
    hn_blocked = blocked[blocked["hardneg"]]
    curve_blocked = blocked[~blocked["hardneg"] & blocked["curve"]]

    detected = _overlaps(events.rename(columns={"t_start_idx": "start", "t_cross_idx": "end"}), m6_ep_win)
    missed = events[~detected].assign(t_cross=lambda d: d["t_cross_idx"])

    m6_fp = m6_eps[~_overlaps(m6_eps, ev_win)].reset_index(drop=True)
    m6_hn_t = _overlap_pairs(m6_fp, hn_win).sort_values(["index", "hn_t_cross"]).drop_duplicates(
        "index").set_index("index")["hn_t_cross"]
    m6_fp = m6_fp.assign(
        curve=is_curve(m6_fp),
        t_cross=pd.Series(m6_fp.index.map(m6_hn_t), index=m6_fp.index).astype("Int64"),
    )

    n_m3_fp, n_ev, n_m6_fp = len(m3_fp), len(events), len(m6_fp)

    def pct(n: int, d: int) -> float:
        return round(100.0 * n / d, 2) if d else 0.0

    rows = []

    def add(cat: str, sub: str, n: int, denom: int) -> None:
        rows.append({"category": cat, "subset": sub, "count": int(n), "share_pct": pct(n, denom)})

    add("curve_fp_blocked", "curve", len(curve_blocked), n_m3_fp)
    add("hardneg_fp_blocked", "all", len(hn_blocked), n_m3_fp)
    for scene, flag in (("curve", True), ("straight", False)):
        add("hardneg_fp_blocked", scene, int((hn_blocked["curve"] == flag).sum()), n_m3_fp)
    add("missed_cutin_fn", "all", len(missed), n_ev)
    missed_curve = is_curve(missed)
    for scene, flag in (("curve", True), ("straight", False)):
        add("missed_cutin_fn", scene, int((missed_curve == flag).sum()), n_ev)
    add("remaining_fp_curve", "curve", int(m6_fp["curve"].sum()), n_m6_fp)
    add("remaining_fp_straight", "straight", int((~m6_fp["curve"]).sum()), n_m6_fp)
    taxonomy = pd.DataFrame(rows, columns=ERROR_TAXONOMY_COLS)

    # --- representative cases ---
    m3_cnt = m3.loc[m3["alarm"] == 1].groupby(_KEY).size().rename("m3_alarm_count")
    m6_max = m6_prob.groupby(_KEY)["prob"].max().rename("m6_max_prob")

    case_frames = []
    for cat, frame, sort, asc in (
        ("curve_fp_blocked", curve_blocked, ["m3_alarm_count", "n_frames"], [False, False]),
        ("hardneg_fp_blocked", hn_blocked, ["m3_alarm_count", "n_frames"], [False, False]),
        ("missed_cutin_fn", missed, ["m6_max_prob"], [True]),
        ("remaining_fp_curve", m6_fp[m6_fp["curve"]], ["m6_max_prob", "n_frames"], [False, False]),
        ("remaining_fp_straight", m6_fp[~m6_fp["curve"]], ["m6_max_prob", "n_frames"], [False, False]),
    ):
        if frame.empty:
            continue
        f = frame.merge(m3_cnt, on=_KEY, how="left").merge(m6_max, on=_KEY, how="left")
        f["m3_alarm_count"] = f["m3_alarm_count"].fillna(0).astype(int)
        if cat == "missed_cutin_fn":
            note = "cut_in window [" + f["t_start_idx"].astype(str) + "," + f["t_cross_idx"].astype(str) + "]"
        else:
            note = "alarm episode [" + f["start"].astype(str) + "," + f["end"].astype(str) + "]"
        f["note"] = np.where(f["m6_max_prob"].isna(), note + "; m6_prob unavailable", note)
        f = f.sort_values([*sort, *_KEY], ascending=[*asc, True, True], na_position="last")
        f = f.drop_duplicates(_KEY).head(n_cases)
        case_frames.append(pd.DataFrame({
            "case_type": cat, "seq_id": f["seq_id"], "track_id": f["track_id"],
            "t_cross_idx": f["t_cross"].astype("Int64"), "m3_alarm_count": f["m3_alarm_count"],
            "m6_max_prob": f["m6_max_prob"].round(4), "note": f["note"],
        }))
    cases = (pd.concat(case_frames, ignore_index=True) if case_frames
             else pd.DataFrame(columns=ERROR_CASE_COLS))[list(ERROR_CASE_COLS)]

    out = Path(out_tables_dir)
    out.mkdir(parents=True, exist_ok=True)
    tax_path, cases_path = out / "error_taxonomy.csv", out / "error_cases.csv"
    taxonomy.to_csv(tax_path, index=False)
    cases.to_csv(cases_path, index=False)
    return tax_path, cases_path
