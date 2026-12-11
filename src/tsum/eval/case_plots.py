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
from tsum.webapp_export import load_shard  # noqa: E402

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


def _lane_offsets(path: np.ndarray, offset: float) -> np.ndarray:
    d = np.gradient(path, axis=0)
    norm = np.hypot(d[:, 0], d[:, 1])
    norm[norm < 1e-9] = 1.0
    normal = np.stack([-d[:, 1] / norm, d[:, 0] / norm], axis=-1)
    return path + offset * normal


def _series(df: pd.DataFrame | None, seq_id: str, track_id: str, col: str, n_steps: int) -> np.ndarray | None:
    if df is None or col not in df.columns:
        return None
    sub = df[(df["seq_id"].astype(str) == seq_id) & (df["track_id"].astype(str) == track_id)]
    out = np.full(n_steps, np.nan)
    for t, v in zip(sub["timestep"].astype(int), sub[col]):
        if 0 <= t < n_steps and pd.notna(v):
            out[t] = float(v)
    return out


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "x"


def _plot_case(case: pd.Series, shard, model_preds: dict[str, pd.DataFrame], out_path: Path) -> Path:
    seq_id, track_id = str(case["seq_id"]), str(case["track_id"])
    row = shard.seq_to_row.get(seq_id)
    if row is None:
        raise KeyError(f"seq_id {seq_id!r} not found in shard {shard.path}")
    slot = shard.slot_of(row, track_id)
    if slot is None:
        raise KeyError(f"track_id {track_id!r} not found in seq {seq_id!r}")
    n_steps = shard.n_steps
    t_cross = int(case["t_cross_idx"]) if pd.notna(case["t_cross_idx"]) else None
    t_ref = min(t_cross if t_cross is not None else n_steps // 2, n_steps - 1)

    ego_pose = np.asarray(shard.ego_pose[row], dtype=np.float64)
    pts = _to_reference_frame(np.asarray(shard.rel_xy[row], dtype=np.float64),
                              np.asarray(shard.valid[row], dtype=bool), ego_pose, t_ref)
    path = _ego_path(ego_pose, t_ref)

    fig, (ax_bev, ax_tl) = plt.subplots(1, 2, figsize=(13, 6.0), gridspec_kw={"width_ratios": [1, 1.6]})
    for off, style in ((LANE_WIDTH / 2, "-"), (-LANE_WIDTH / 2, "-"), (1.5 * LANE_WIDTH, "--"), (-1.5 * LANE_WIDTH, "--")):
        lane = _lane_offsets(path, off)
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
        alarm = _series(model_preds.get(name), seq_id, track_id, "alarm", n_steps)
        if alarm is None:
            continue
        band_y = 1.06 + 0.06 * k
        on = np.nan_to_num(alarm) > 0.5
        ax_tl.fill_between(t_axis, band_y, band_y + 0.04, where=on, step="mid", color="#5c677d", alpha=0.9)
        ax_tl.text(-0.1, band_y + 0.02, f"{name} alarm", ha="right", va="center", fontsize=8)
        drew = True
    for name, color in zip(PROB_MODELS, ("#7f8fa6", "#1f2a44")):
        prob = _series(model_preds.get(name), seq_id, track_id, "prob", n_steps)
        if prob is not None:
            ax_tl.plot(t_axis, prob, color=color, lw=1.8, label=f"{name} prob")
            drew = True
    if not drew:
        ax_tl.text(0.5, 0.5, "no model predictions supplied", transform=ax_tl.transAxes,
                   ha="center", va="center", color="#5c677d")
    ax_tl.set_xlim(0, (n_steps - 1) / HZ)
    ax_tl.set_ylim(0, 1.25)
    ax_tl.set_xlabel("time (s)")
    ax_tl.set_ylabel("cut-in probability")
    ax_tl.grid(alpha=0.25)
    ax_tl.legend(loc="upper right", bbox_to_anchor=(1.0, 0.83), fontsize=8, frameon=False)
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
) -> list[Path]:
    """Save up to `max_per_category` BEV + probability-timeline PNGs per `case_type`."""
    _use_korean_font()
    cases = pd.read_csv(cases_csv, dtype={"seq_id": str, "track_id": str})
    validate_dataframe(cases, ERROR_CASE_COLS, "cases_csv")
    shard = load_shard(Path(shard_path))
    out_dir = Path(out_dir)
    written: list[Path] = []
    for case_type, grp in cases.groupby("case_type", sort=True):
        for k, (_, case) in enumerate(grp.head(max(int(max_per_category), 0)).iterrows()):
            name = f"{_safe(str(case_type))}_{k + 1:02d}_{_safe(str(case['seq_id']))}_{_safe(str(case['track_id']))}.png"
            written.append(_plot_case(case, shard, model_preds, out_dir / name))
    return written
