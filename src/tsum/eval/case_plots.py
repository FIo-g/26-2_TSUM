"""Representative success/failure case figures: BEV trajectory + per-frame probability timeline (Track 5)."""
from __future__ import annotations

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tsum.schema import AV2_ATTRIBUTION, ERROR_CASE_COLS, HZ, LABEL_FRAMES, LANE_WIDTH, validate_dataframe  # noqa: E402
from tsum.webapp_export import filter_preds_by_seqs, load_shard, normalize_id  # noqa: E402

CASE_TITLES: dict[str, str] = {
    "curve_fp_blocked": "Curve false alarm blocked (M3 alarm -> M6 quiet)",
    "hardneg_fp_blocked": "Lane-touch / hard-negative alarm blocked",
    "missed_cutin_fn": "Missed real cut-in (FN)",
    "remaining_fp_curve": "Remaining false alarm (curve)",
    "remaining_fp_straight": "Remaining false alarm (straight)",
}
ALARM_MODELS: tuple[str, ...] = ("M1", "M3")
PROB_MODELS: tuple[str, ...] = ("M5", "M6")
_KOREAN_FONTS = ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic", "Noto Sans CJK KR", "Noto Sans KR")


def _use_korean_font() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _KOREAN_FONTS:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _to_reference_frame(rel_xy: np.ndarray, valid: np.ndarray, ego_pose: np.ndarray, t_ref: int) -> np.ndarray:
    """Re-express per-timestep ego-frame points in the ego frame at `t_ref` (NaN where invalid)."""
    pose = np.asarray(ego_pose, dtype=np.float64)
    cos_h, sin_h = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    rx, ry = rel_xy[..., 0], rel_xy[..., 1]
    gx = pose[:, 0] + cos_h * rx - sin_h * ry
    gy = pose[:, 1] + sin_h * rx + cos_h * ry
    x0, y0, h0 = pose[t_ref]
    dx, dy = gx - x0, gy - y0
    out = np.stack([np.cos(h0) * dx + np.sin(h0) * dy, -np.sin(h0) * dx + np.cos(h0) * dy], axis=-1)
    out[~valid] = np.nan
    return out


def _ego_path(ego_pose: np.ndarray, t_ref: int) -> np.ndarray:
    pose = np.asarray(ego_pose, dtype=np.float64)
    x0, y0, h0 = pose[t_ref]
    dx, dy = pose[:, 0] - x0, pose[:, 1] - y0
    return np.stack([np.cos(h0) * dx + np.sin(h0) * dy, -np.sin(h0) * dx + np.cos(h0) * dy], axis=-1)


def _moving_path(path: np.ndarray, min_step: float = 0.2) -> np.ndarray:
    """Drop near-duplicate ego positions (stopped ego) so lane normals stay well defined."""
    keep = [0]
    for i in range(1, len(path)):
        if np.hypot(*(path[i] - path[keep[-1]])) >= min_step:
            keep.append(i)
    return path[keep]


def _lane_offsets(path: np.ndarray, offset: float) -> np.ndarray:
    d = np.gradient(path, axis=0)
    norm = np.hypot(d[:, 0], d[:, 1])
    norm[norm < 1e-9] = 1.0
    normal = np.stack([-d[:, 1] / norm, d[:, 0] / norm], axis=-1)
    return path + offset * normal


def _index_case_preds(model_preds: dict[str, pd.DataFrame], keys: set[tuple[str, str]]) -> dict[str, dict]:
    """Filter each prediction table to the case keys once and group by (seq_id, track_id)."""
    seqs = {s for s, _ in keys}
    out: dict[str, dict] = {}
    for name, df in model_preds.items():
        sub = filter_preds_by_seqs(df, seqs)
        if not sub.empty:
            sub = sub.assign(
                seq_id=sub["seq_id"].astype(str).map(normalize_id),
                track_id=sub["track_id"].astype(str).map(normalize_id),
            )
            groups = {k: g for k, g in sub.groupby(["seq_id", "track_id"], sort=False) if k in keys}
        else:
            groups = {}
        out[name] = {"cols": set(df.columns), "groups": groups}
    return out


def _resolve_thresholds(
    thresholds: dict[str, dict[str, float]] | None, name: str,
) -> tuple[float | None, float | None]:
    if not thresholds:
        return None, None
    entry = thresholds.get(name) or thresholds.get(name.lower())
    if not isinstance(entry, dict):
        return None, None
    hr = entry.get("op_high_recall", entry.get("high_recall"))
    bal = entry.get("op_balanced", entry.get("balanced"))
    return (
        float(hr) if hr is not None and np.isfinite(float(hr)) else None,
        float(bal) if bal is not None and np.isfinite(float(bal)) else None,
    )


def _series(index: dict, name: str, seq_id: str, track_id: str, col: str, n_steps: int) -> np.ndarray | None:
    entry = index.get(name)
    if entry is None or col not in entry["cols"]:
        return None
    out = np.full(n_steps, np.nan)
    sub = entry["groups"].get((seq_id, track_id))
    if sub is None:
        return out
    for t, v in zip(pd.to_numeric(sub["timestep"], errors="coerce"), pd.to_numeric(sub[col], errors="coerce")):
        if pd.notna(t) and 0 <= int(t) < n_steps and pd.notna(v) and np.isfinite(v):
            out[int(t)] = float(v)
    return out


def _reference_frame(case: pd.Series, index: dict, seq_id: str, track_id: str, n_steps: int) -> int:
    """t_cross when given; else the first M3/M1 alarm; else the M6/M5 probability peak; else mid-scene."""
    if pd.notna(case["t_cross_idx"]):
        return int(min(max(int(case["t_cross_idx"]), 0), n_steps - 1))
    for name in ("M3", "M1"):
        alarm = _series(index, name, seq_id, track_id, "alarm", n_steps)
        if alarm is not None and (np.nan_to_num(alarm) > 0.5).any():
            return int(np.argmax(np.nan_to_num(alarm) > 0.5))
    for name in ("M6", "M5"):
        prob = _series(index, name, seq_id, track_id, "prob", n_steps)
        if prob is not None and np.isfinite(prob).any():
            return int(np.nanargmax(prob))
    return n_steps // 2


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "x"


def _plot_case(
    case: pd.Series,
    shard,
    index: dict,
    out_path: Path,
    thresholds: dict[str, dict[str, float]] | None = None,
) -> Path:
    seq_id, track_id = normalize_id(case["seq_id"]), normalize_id(case["track_id"])
    row = shard.seq_to_row.get(seq_id)
    if row is None:
        raise KeyError(f"seq_id {seq_id!r} not found in shard {shard.path}")
    slot = shard.slot_of(row, track_id)
    if slot is None:
        raise KeyError(f"track_id {track_id!r} not found in seq {seq_id!r}")
    n_steps = shard.n_steps
    t_cross = int(case["t_cross_idx"]) if pd.notna(case["t_cross_idx"]) else None
    t_ref = _reference_frame(case, index, seq_id, track_id, n_steps)

    ego_pose = np.asarray(shard.ego_pose[row], dtype=np.float64)
    pts = _to_reference_frame(np.asarray(shard.rel_xy[row], dtype=np.float64),
                              np.asarray(shard.valid[row], dtype=bool), ego_pose, t_ref)
    path = _ego_path(ego_pose, t_ref)

    fig, (ax_bev, ax_tl) = plt.subplots(1, 2, figsize=(13, 6.0), gridspec_kw={"width_ratios": [1, 1.6]})
    lane_path = _moving_path(path)
    lane_offsets = ((LANE_WIDTH / 2, "-"), (-LANE_WIDTH / 2, "-"), (1.5 * LANE_WIDTH, "--"), (-1.5 * LANE_WIDTH, "--"))
    for off, style in lane_offsets if len(lane_path) >= 50 else ():  # skip guides unless the ego moves >= 10 m
        lane = _lane_offsets(lane_path, off)
        ax_bev.plot(lane[:, 1], lane[:, 0], style, color="#9aa4b2", lw=0.8, zorder=1)
    for other in range(pts.shape[0]):
        if other != slot and np.isfinite(pts[other]).any():
            ax_bev.plot(pts[other, :, 1], pts[other, :, 0], color="#c9ced6", lw=0.8, zorder=2)
    ax_bev.plot(path[:, 1], path[:, 0], color="#1f2a44", lw=2.0, label="ego path", zorder=3)
    tgt = pts[slot]
    ax_bev.plot(tgt[: t_ref + 1, 1], tgt[: t_ref + 1, 0], color="#d9480f", lw=2.2, label="target past", zorder=4)
    ax_bev.plot(tgt[t_ref:, 1], tgt[t_ref:, 0], color="#d9480f", lw=2.2, ls=":", label="target future", zorder=4)
    if np.isfinite(tgt[t_ref]).all():
        ax_bev.scatter([tgt[t_ref, 1]], [tgt[t_ref, 0]], s=50, color="#d9480f", zorder=5)
    ax_bev.scatter([0.0], [0.0], marker="^", s=90, color="#1f2a44", zorder=5)
    ax_bev.set_xlim(15, -15)  # left of ego drawn on the left
    ax_bev.set_ylim(-15, 50)
    ax_bev.set_aspect("equal", adjustable="box")
    ax_bev.set_xlabel("lateral y (m, left +)")
    ax_bev.set_ylabel("longitudinal x (m)")
    ax_bev.set_title(f"BEV @ t={t_ref} ({t_ref / HZ:.1f}s), ego frame", fontsize=10)
    ax_bev.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8, frameon=False)
    ax_bev.grid(alpha=0.25)

    t_axis = np.arange(n_steps) / HZ
    if t_cross is not None:
        ax_tl.axvspan(max(0, t_cross - LABEL_FRAMES) / HZ, t_cross / HZ, color="#d9480f", alpha=0.12,
                      label="label window (2.5 s)")
        ax_tl.axvline(t_cross / HZ, color="#d9480f", lw=1.0, ls="--")
    drew = False
    for k, name in enumerate(ALARM_MODELS):
        alarm = _series(index, name, seq_id, track_id, "alarm", n_steps)
        if alarm is None:
            continue
        band_y = 1.06 + 0.06 * k
        on = np.nan_to_num(alarm) > 0.5
        ax_tl.fill_between(t_axis, band_y, band_y + 0.04, where=on, step="mid", color="#5c677d", alpha=0.9)
        ax_tl.text(
            0.15, band_y + 0.02, f"{name} alarm", ha="left", va="center", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.5},
        )
        drew = True
    for name, color in zip(PROB_MODELS, ("#7f8fa6", "#1f2a44")):
        prob = _series(index, name, seq_id, track_id, "prob", n_steps)
        if prob is not None:
            ax_tl.plot(t_axis, prob, color=color, lw=1.8, label=f"{name} prob")
            hr, bal = _resolve_thresholds(thresholds, name)
            alpha = 0.9 if name == "M6" else 0.55
            if hr is not None:
                ax_tl.axhline(hr, color="#e67700", lw=1.1, ls="--", alpha=alpha,
                              label=f"{name} Op-HighRecall ({hr:.2f})")
            if bal is not None:
                ax_tl.axhline(bal, color="#c92a2a", lw=1.1, ls="-.", alpha=alpha,
                              label=f"{name} Op-Balanced ({bal:.2f})")
            drew = True
    if not drew:
        ax_tl.text(0.5, 0.5, "no model predictions supplied", transform=ax_tl.transAxes,
                   ha="center", va="center", color="#5c677d")
    ax_tl.set_xlim(0, (n_steps - 1) / HZ)
    ax_tl.set_ylim(0, 1.25)
    ax_tl.set_xlabel("time (s)")
    ax_tl.set_ylabel("cut-in probability")
    ax_tl.grid(alpha=0.25)
    if ax_tl.get_legend_handles_labels()[0]:
        ax_tl.legend(loc="upper right", bbox_to_anchor=(1.0, 0.83), fontsize=7.5, frameon=False)
    m6 = case.get("m6_max_prob")
    m3 = case.get("m3_alarm_count")
    stats = [f"seq {seq_id}", f"track {track_id}"]
    if pd.notna(m3):
        stats.append(f"M3 alarms {int(m3)}")
    if pd.notna(m6):
        stats.append(f"M6 max {float(m6):.2f}")
    ax_tl.set_title(" | ".join(stats), fontsize=10)

    case_type = str(case["case_type"])
    note = "" if pd.isna(case.get("note")) else f" — {case['note']}"
    fig.suptitle(f"{CASE_TITLES.get(case_type, case_type)}{note}", fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.01, AV2_ATTRIBUTION, fontsize=8, color="#5c677d", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_error_cases(
    cases_csv: Path,
    shard_path: Path,
    model_preds: dict[str, pd.DataFrame],
    out_dir: Path,
    max_per_category: int = 3,
    thresholds: dict[str, dict[str, float]] | None = None,
) -> list[Path]:
    """Save up to `max_per_category` BEV + probability-timeline PNGs per `case_type`."""
    _use_korean_font()
    cases = pd.read_csv(cases_csv, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(cases, ERROR_CASE_COLS, "cases_csv")
    cases = cases.assign(case_type=cases["case_type"].fillna("unknown").astype(str),
                         t_cross_idx=pd.to_numeric(cases["t_cross_idx"], errors="coerce"))
    shard = load_shard(Path(shard_path))
    keys = {(normalize_id(s), normalize_id(t)) for s, t in zip(cases["seq_id"], cases["track_id"])}
    index = _index_case_preds(model_preds, keys)
    out_dir = Path(out_dir)
    written: list[Path] = []
    skipped: list[tuple[str, str, str, str]] = []
    limit = max(int(max_per_category), 0)
    for case_type, grp in cases.groupby("case_type", sort=True):
        n_ok = 0
        for _, case in grp.iterrows():
            if n_ok >= limit:
                break
            name = (f"{_safe(case_type)}_{n_ok + 1:02d}_{_safe(normalize_id(case['seq_id']))}_"
                    f"{_safe(normalize_id(case['track_id']))}.png")
            try:
                written.append(_plot_case(case, shard, index, out_dir / name, thresholds=thresholds))
                n_ok += 1
            except KeyError as exc:  # missing seq/track: record and try the next case of this type
                skipped.append((case_type, str(case["seq_id"]), str(case["track_id"]), str(exc)))
    if skipped:
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(skipped, columns=["case_type", "seq_id", "track_id", "reason"]).to_csv(
            out_dir / "skipped_cases.csv", index=False)
    return written
