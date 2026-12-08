"""Shared frozen constants, validation helpers, and offline mock workspace."""
from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import pickle
from typing import Any
import zipfile

import numpy as np
import pandas as pd

ROI_X_MIN: float = 0.0
ROI_X_MAX: float = 35.0
ROI_Y_ABS: float = 8.0

OBS_STEPS: int = 20
PRED_STEPS: int = 30
LABEL_FRAMES: int = 25
STAY_FRAMES: int = 10
HZ: float = 10.0
LANE_WIDTH: float = 3.5

T_CROSS_MAIN_MIN: int = 44
T_CROSS_MAIN_MAX: int = 99
T_CROSS_ALL_MIN: int = 25

MEMBER_TO_TRACK: dict[str, str] = {
    "권세현": "Track 1",
    "김영진": "Track 2",
    "김태형": "Track 3",
    "오준수": "Track 4",
    "이제원": "Track 5",
}

TRACK_OWNERSHIP: dict[str, tuple[str, ...]] = {
    "Track 1": (
        "src/tsum/labels/extract.py",
        "src/tsum/labels/split.py",
        "src/tsum/eval/error_taxonomy.py",
        "tests/test_labels.py",
        "results/tables/error_*.csv",
    ),
    "Track 2": (
        "src/tsum/features/curvature.py",
        "src/tsum/features/past_features.py",
        "src/tsum/features/e2_features.py",
        "src/tsum/models/m4_rule.py",
        "src/tsum/models/m6_mlp.py",
        "tests/test_curvature.py",
        "tests/test_past_features.py",
        "tests/test_e2_features.py",
    ),
    "Track 3": (
        "AGENTS.md",
        "CLAUDE.md",
        ".gitignore",
        "pyproject.toml",
        "configs/default.yaml",
        "src/tsum/__init__.py",
        "src/tsum/labels/__init__.py",
        "src/tsum/features/__init__.py",
        "src/tsum/models/__init__.py",
        "src/tsum/eval/__init__.py",
        "src/tsum/schema.py",
        "scripts/check_ownership.py",
        "scripts/setup_desktop_env.sh",
        "scripts/check_gpu_idle.sh",
        "scripts/run_pipeline.py",
        "tests/test_schema.py",
    ),
    "Track 4": (
        "src/tsum/models/m5_lgbm.py",
        "src/tsum/models/m6_stack.py",
        "src/tsum/eval/metrics_adapter.py",
        "src/tsum/eval/pr_curve.py",
        "src/tsum/eval/operating_point.py",
        "tests/test_eval.py",
        "results/tables/model_*.csv",
        "results/tables/model_*.md",
        "results/figures/pr_curves*",
        "results/figures/fp_comparison*",
    ),
    "Track 5": (
        "src/tsum/webapp_export.py",
        "src/tsum/eval/case_plots.py",
        "webapp/index.html",
        "webapp/app.js",
        "webapp/style.css",
        "tests/test_webapp_export.py",
        "results/figures/cases/",
    ),
}

LABEL_COLS: tuple[str, ...] = (
    "seq_id", "track_id", "event_type", "t_start_idx",
    "t_cross_idx", "t_end_idx", "side", "rule_version",
)
HARDNEG_COLS: tuple[str, ...] = ("seq_id", "track_id", "t_cross_idx", "reason", "x_at_cross")
EXCLUDE_COLS: tuple[str, ...] = ("seq_id", "track_id", "reason")
PRED_COLS: tuple[str, ...] = ("seq_id", "track_id", "timestep", "alarm")
PROB_COLS: tuple[str, ...] = ("seq_id", "track_id", "timestep", "prob", "alarm")
KEY_COLS: tuple[str, ...] = ("seq_id", "track_id", "timestep")

PAST_FEATURE_COLS: tuple[str, ...] = (
    "x_tc", "y_tc", "abs_y_tc", "y_curv_tc", "abs_y_curv_tc", "dist_to_bound_curv",
    "v_lat_app_05", "v_lat_app_10", "v_lat_app_20",
    "v_lat_app_curv_05", "v_lat_app_curv_10", "v_lat_app_curv_20",
    "vx_rel_10", "ax_rel_20", "ay_lat_curv_20",
    "approach_frac_10", "approach_frac_20", "rebound_delta",
    "lat_sign_reversed", "steps_since_reversal", "ttc_curv",
    "v_ego", "omega_ego", "kappa_ego", "obs_valid_count", "recent_gap_05",
)

E2_FEATURE_COLS: tuple[str, ...] = (
    "min_abs_y_curv_pred", "min_dist_to_bound_pred", "t_cross_pred", "x_at_cross_pred",
    "stay_ratio_after_cross", "y_curv_pred_1s", "y_curv_pred_2s", "y_curv_pred_25s",
    "y_curv_pred_3s", "lat_shift_e2_25s", "e2_cv_y_diff_25s", "e2_cv_y_diff_3s",
    "e2_rule_alarm_vote", "seed_std_1s", "seed_std_2s", "seed_std_3s",
)

ERROR_TAXONOMY_COLS: tuple[str, ...] = ("category", "subset", "count", "share_pct")
ERROR_CASE_COLS: tuple[str, ...] = (
    "case_type", "seq_id", "track_id", "t_cross_idx", "m3_alarm_count", "m6_max_prob", "note",
)
WEBAPP_BUNDLE_REQUIRED_KEYS: tuple[str, ...] = ("meta", "scenarios")
AV2_ATTRIBUTION: str = "Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0"

_TYPE_NAMES: list[str] = [
    "vehicle", "pedestrian", "motorcyclist", "cyclist", "bus",
    "static", "background", "construction", "riderless_bicycle", "unknown",
]


def roi_mask(x_tc: Any, y_tc: Any, valid_tc: Any) -> np.ndarray:
    """Return boolean mask for valid actors inside the Stage-1 ROI gate."""
    x = np.asarray(x_tc, dtype=np.float64)
    y = np.asarray(y_tc, dtype=np.float64)
    valid = np.asarray(valid_tc, dtype=bool)
    return (
        valid
        & np.isfinite(x)
        & np.isfinite(y)
        & (x >= ROI_X_MIN)
        & (x <= ROI_X_MAX)
        & (np.abs(y) <= ROI_Y_ABS)
    )


def validate_dataframe(df: pd.DataFrame, required_cols: Sequence[str], name: str) -> None:
    """Raise ValueError naming `name` and missing columns when validation fails."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _cutin_y(t_total: int = 110, t_cross: int = 55) -> np.ndarray:
    t_start = max(0, t_cross - 25)
    t_end = min(t_total - 1, t_cross + 15)
    y = np.full(t_total, 0.3, dtype=np.float32)
    y[:t_start] = 3.2
    y[t_start:t_cross + 1] = np.linspace(3.2, 1.75, t_cross - t_start + 1, dtype=np.float32)
    if t_end > t_cross:
        y[t_cross + 1:t_end + 1] = np.linspace(1.65, 0.3, t_end - t_cross, dtype=np.float32)
    return y


def _encroach_y(t_total: int = 110) -> np.ndarray:
    y = np.full(t_total, -2.5, dtype=np.float32)
    y[:40] = -2.4
    y[40:48] = np.linspace(-2.4, -1.8, 8, dtype=np.float32)
    y[48:53] = -1.5  # 5 frames (< STAY_FRAMES) inside ego lane
    y[53:60] = np.linspace(-1.8, -2.5, 7, dtype=np.float32)
    return y


def _rebound_y(t_total: int = 110) -> np.ndarray:
    y = np.full(t_total, 2.8, dtype=np.float32)
    y[:30] = 2.2
    y[30:56] = np.linspace(2.2, 1.9, 26, dtype=np.float32)
    y[56:71] = np.linspace(1.9, 2.8, 15, dtype=np.float32)
    return y


def _ego_trajectory(t_total: int, curved: bool) -> np.ndarray:
    t = np.arange(t_total, dtype=np.float64)
    if not curved:
        return np.column_stack([t * 1.5, np.zeros(t_total), np.zeros(t_total)])
    radius = 250.0
    theta = t * 0.004  # >= 5 deg turn over 5s (50 steps)
    return np.column_stack([radius * np.sin(theta), radius * (1.0 - np.cos(theta)), theta])


def _write_shard(
    shard_dir: Path,
    seq_ids: list[str],
    rel_xy: np.ndarray,
    valid: np.ndarray,
    agent_meta: np.ndarray,
    ego_pose: np.ndarray,
    track_rows: list[tuple[int, int, str]],
    source: str = "av2mf",
) -> Path:
    shard_dir.mkdir(parents=True, exist_ok=True)
    np.save(shard_dir / "rel_xy.npy", rel_xy)
    np.save(shard_dir / "valid.npy", valid)
    np.save(shard_dir / "agent_meta.npy", agent_meta)
    np.save(shard_dir / "ego_pose.npy", ego_pose)
    pd.DataFrame({"row": np.arange(len(seq_ids), dtype=np.int32), "seq_id": seq_ids}).astype(
        {"seq_id": "string"}
    ).to_parquet(shard_dir / "seq_ids.parquet", index=False)
    pd.DataFrame(track_rows, columns=["row", "slot", "track_id"]).astype(
        {"row": "int32", "slot": "int16", "track_id": "string"}
    ).to_parquet(shard_dir / "track_ids.parquet", index=False)
    meta = {
        "S": int(rel_xy.shape[0]),
        "A": int(rel_xy.shape[1]),
        "T": int(rel_xy.shape[2]),
        "source": source,
        "type_names": _TYPE_NAMES,
    }
    (shard_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return shard_dir


def _build_shard_arrays(
    seq_ids: list[str],
    shard_name: str,
    n_slots: int = 8,
    n_steps: int = 110,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, str]]]:
    n_seq = len(seq_ids)
    rel_xy = np.zeros((n_seq, n_slots, n_steps, 2), dtype=np.float32)
    valid = np.zeros((n_seq, n_slots, n_steps), dtype=bool)
    agent_meta = np.full((n_seq, n_slots, 2), -1, dtype=np.int8)
    ego_pose = np.zeros((n_seq, n_steps, 3), dtype=np.float64)
    track_rows: list[tuple[int, int, str]] = []

    def put(row: int, slot: int, track_id: str, x_vals: Any, y_vals: Any, cat: int = 2) -> None:
        rel_xy[row, slot, :, 0] = x_vals
        rel_xy[row, slot, :, 1] = y_vals
        valid[row, slot, :] = True
        agent_meta[row, slot] = (0, cat)
        track_rows.append((row, slot, track_id))

    for s_idx in range(n_seq):
        ego_pose[s_idx] = _ego_trajectory(n_steps, curved=(s_idx >= 2))
        if shard_name == "val":
            if s_idx == 0:
                put(0, 0, "cutin_veh", 15.0, _cutin_y(n_steps, t_cross=55))
                put(0, 1, "encroach_veh", 18.0, _encroach_y(n_steps))
            elif s_idx == 1:
                put(1, 0, "far_veh", 45.0, 0.0)
                put(1, 1, "hn_veh", 15.0, _rebound_y(n_steps))
            else:
                put(s_idx, 0, f"curve_veh_{s_idx}", 20.0, -3.5)
        elif shard_name == "train-0" and s_idx == 0:
            put(0, 0, "cutin_veh", 15.0, _cutin_y(n_steps, t_cross=55))
            put(0, 1, "hn_veh", 15.0, _encroach_y(n_steps))
        elif shard_name == "train-3" and s_idx == 0:
            put(0, 0, "early_cutin_veh", 15.0, _cutin_y(n_steps, t_cross=35))
            put(0, 1, "cutin_veh", 15.0, _cutin_y(n_steps, t_cross=55))
        else:
            put(s_idx, 0, f"bg_veh_{s_idx}", 20.0, -3.5)

    return rel_xy, valid, agent_meta, ego_pose, track_rows


def _write_av2_scenario(
    out_dir: Path,
    seq_id: str,
    rel_xy_row: np.ndarray,
    valid_row: np.ndarray,
    agent_meta_row: np.ndarray,
    ego_pose_row: np.ndarray,
    tracks_for_row: list[tuple[int, str]],
) -> None:
    scen_dir = out_dir / seq_id
    scen_dir.mkdir(parents=True, exist_ok=True)
    n_steps = ego_pose_row.shape[0]
    timesteps = np.arange(n_steps, dtype=np.int64)
    frames = [
        pd.DataFrame({
            "scenario_id": seq_id,
            "track_id": "AV",
            "object_type": "vehicle",
            "object_category": 3,
            "timestep": timesteps,
            "position_x": ego_pose_row[:, 0],
            "position_y": ego_pose_row[:, 1],
            "heading": ego_pose_row[:, 2],
        })
    ]
    cos_h = np.cos(ego_pose_row[:, 2])
    sin_h = np.sin(ego_pose_row[:, 2])
    for slot, track_id in tracks_for_row:
        mask = valid_row[slot]
        if not mask.any():
            continue
        rx = rel_xy_row[slot, mask, 0].astype(np.float64)
        ry = rel_xy_row[slot, mask, 1].astype(np.float64)
        px = ego_pose_row[mask, 0] + cos_h[mask] * rx - sin_h[mask] * ry
        py = ego_pose_row[mask, 1] + sin_h[mask] * rx + cos_h[mask] * ry
        dx = np.gradient(px) if len(px) > 1 else np.ones_like(px)
        dy = np.gradient(py) if len(py) > 1 else np.zeros_like(py)
        frames.append(
            pd.DataFrame({
                "scenario_id": seq_id,
                "track_id": track_id,
                "object_type": _TYPE_NAMES[int(agent_meta_row[slot, 0])],
                "object_category": int(agent_meta_row[slot, 1]),
                "timestep": timesteps[mask],
                "position_x": px,
                "position_y": py,
                "heading": np.arctan2(dy, dx),
            })
        )
    pd.concat(frames, ignore_index=True).to_parquet(scen_dir / f"scenario_{seq_id}.parquet", index=False)
    centerline = [[float(x), 0.0] for x in range(-20, 260, 5)]
    map_data = {"lane_segments": {"ego_lane": {"centerline": centerline, "width": LANE_WIDTH}}}
    (scen_dir / f"log_map_archive_{seq_id}.json").write_text(json.dumps(map_data), encoding="utf-8")


def _write_sehyun_mock(sehyun_dir: Path) -> None:
    sehyun_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "common.py": _MOCK_COMMON_PY,
        "rules.py": _MOCK_RULES_PY,
        "av2_lanes.py": _MOCK_AV2_LANES_PY,
        "baseline.py": _MOCK_BASELINE_PY,
        "metrics.py": _MOCK_METRICS_PY,
    }
    for fname, body in files.items():
        (sehyun_dir / fname).write_text(body, encoding="utf-8")


def make_mock_workspace(root: Path, n_seqs: int = 8) -> dict[str, Path]:
    """Build an isolated synthetic workspace with shards, AV2 scenarios, labels, and sehyun_1130 mocks."""
    root = Path(root)
    n_seq = max(int(n_seqs), 2)
    cache_root = root / "cache"
    av2_val = root / "av2" / "mf" / "val"
    sehyun_dir = root / "sehyun_1130"
    labels_train_dir = root / "labels_train"
    excludes_dir = labels_train_dir / "excludes"
    excludes_dir.mkdir(parents=True, exist_ok=True)

    shard_prefixes = {
        "train-0": "0000",
        "train-1": "1000",
        "train-2": "2000",
        "train-3": "3000",
        "val": "val",
    }
    val_payload: tuple[Any, ...] | None = None
    val_seq_ids: list[str] = []

    for shard_name, prefix in shard_prefixes.items():
        seq_ids = [f"{prefix}_{i:04d}" for i in range(n_seq)]
        rel_xy, valid, agent_meta, ego_pose, track_rows = _build_shard_arrays(seq_ids, shard_name)
        _write_shard(cache_root / shard_name, seq_ids, rel_xy, valid, agent_meta, ego_pose, track_rows)
        if shard_name == "val":
            val_seq_ids = seq_ids
            val_payload = (rel_xy, valid, agent_meta, ego_pose, track_rows)

    cutin_seq_id = val_seq_ids[0]
    hardneg_seq_id = val_seq_ids[1]
    assert val_payload is not None
    rel_xy, valid, agent_meta, ego_pose, track_rows = val_payload
    for row_idx, seq_id in ((0, cutin_seq_id), (1, hardneg_seq_id)):
        row_tracks = [(slot, tid) for r, slot, tid in track_rows if r == row_idx]
        _write_av2_scenario(av2_val, seq_id, rel_xy[row_idx], valid[row_idx], agent_meta[row_idx], ego_pose[row_idx], row_tracks)

    pd.DataFrame(
        [
            ("0000_0000", "cutin_veh", "cut_in", 30, 55, 70, "left", "v0.3.1"),
            ("3000_0000", "early_cutin_veh", "cut_in", 10, 35, 50, "left", "v0.3.1"),
            ("3000_0000", "cutin_veh", "cut_in", 30, 55, 70, "left", "v0.3.1"),
        ],
        columns=LABEL_COLS,
    ).to_csv(labels_train_dir / "labels_v0.3.1.csv", index=False)

    pd.DataFrame(
        [("0000_0000", "hn_veh", 50, "lane_encroachment", 15.0)],
        columns=HARDNEG_COLS,
    ).to_csv(labels_train_dir / "hard_negatives.csv", index=False)

    pd.DataFrame(
        [("3000_0000", "early_cutin_veh", "t_cross_lt_44")],
        columns=EXCLUDE_COLS,
    ).to_csv(excludes_dir / "t_cross_44미만.csv", index=False)

    val_labels_csv = sehyun_dir / "labels_v0.3.1.csv"
    val_hardneg_csv = sehyun_dir / "어려운음성목록.csv"
    _write_sehyun_mock(sehyun_dir)
    pd.DataFrame(
        [(cutin_seq_id, "cutin_veh", "cut_in", 30, 55, 70, "left", "v0.3.1")],
        columns=LABEL_COLS,
    ).to_csv(val_labels_csv, index=False)
    pd.DataFrame(
        [(hardneg_seq_id, "hn_veh", 55, "near_miss", 15.0)],
        columns=HARDNEG_COLS,
    ).to_csv(val_hardneg_csv, index=False)

    for seed in (0, 1, 2):
        ckpt = root / f"runs/e2-p25-s{seed}/checkpoints/best.ckpt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ckpt, "w") as zf:
            zf.writestr(
                "archive/data.pkl",
                pickle.dumps({"arch": "TrajModel", "seed": seed, "d_model": 192, "state_dict": {}}, protocol=2),
            )
            zf.writestr("archive/version", b"3\n")
            zf.writestr("archive/byteorder", b"little")

    return {
        "cache_val": cache_root / "val",
        "cache_root": cache_root,
        "av2_val": av2_val,
        "sehyun_dir": sehyun_dir,
        "labels_train_dir": labels_train_dir,
        "val_labels_csv": val_labels_csv,
        "val_hardneg_csv": val_hardneg_csv,
        "cutin_seq_id": cutin_seq_id,  # type: ignore[dict-item]
        "hardneg_seq_id": hardneg_seq_id,  # type: ignore[dict-item]
    }


_MOCK_COMMON_PY = '''"""Mock sehyun_1130 common constants."""
HZ = 10.0
DEFAULT_W = 3.5
LANE_WIDTH = 3.5
LABEL_FRAMES = 25
STAY_FRAMES = 10
X_MIN = 0.0
X_MAX = 30.0
Y_ABS = 8.0
RULE_VERSION = "v0.3.1"
'''

_MOCK_RULES_PY = '''"""Offline sehyun_1130 compatible rule alarm and labeler."""
import numpy as np

DEFAULT_W = 3.5
X_MIN = 0.0
X_MAX = 30.0
LABEL_FRAMES = 25
STAY_FRAMES = 10
RULE_VERSION = "v0.3.1"


def alarm_from_prediction(past_xy, future_xy, w: float = DEFAULT_W, horizon: int = LABEL_FRAMES) -> int:
    past = np.asarray(past_xy, dtype=np.float64)
    fut = np.asarray(future_xy, dtype=np.float64)
    xy = np.vstack([past, fut[:horizon]])
    x, y = xy[:, 0], xy[:, 1]
    valid = np.isfinite(x) & np.isfinite(y)
    hw = w / 2.0
    obs = len(past)
    for t in range(max(1, obs - 1), len(xy)):
        if not valid[t] or not (X_MIN <= x[t] <= X_MAX) or abs(y[t]) > hw:
            continue
        prev_valid = np.flatnonzero(valid[:t])
        if prev_valid.size == 0 or not (abs(y[prev_valid]) > hw).any():
            continue
        # Last valid point before entering must be outside lane boundary
        if abs(y[prev_valid[-1]]) <= hw:
            continue
        tail = xy[t:min(len(xy), t + STAY_FRAMES)]
        tail_v = valid[t:min(len(xy), t + STAY_FRAMES)]
        if tail_v.any() and (np.abs(tail[tail_v, 1]) <= hw).all():
            return 1
    return 0


def label_track(
    d,
    w=None,
    x=None,
    y=None,
    valid=None,
    speed=None,
    angle=None,
    ego_lane_change=None,
    track_id: str = "",
    seq_id: str = "",
    object_category: int = 2,
    **_kwargs,
) -> dict:
    d_arr = np.asarray(d, dtype=np.float64)
    n = len(d_arr)
    w_arr = np.full(n, DEFAULT_W, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    v_arr = np.isfinite(d_arr) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(d_arr))
    x_arr = np.full(n, 15.0, dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    hw = w_arr / 2.0
    events, rejected = [], []

    t = 1
    while t < n:
        if v_arr[t] and v_arr[t - 1] and abs(d_arr[t]) <= hw[t] and abs(d_arr[t - 1]) > hw[t - 1]:
            t_cross = t
            t_start = max(0, t_cross - LABEL_FRAMES)
            out_idx = next((k for k in range(t_cross + 1, n) if not v_arr[k] or abs(d_arr[k]) > hw[k]), n)
            stay_len = out_idx - t_cross
            x_cross = float(x_arr[t_cross])
            ang_ok = True if angle is None else abs(float(np.asarray(angle)[t_cross])) <= (np.pi / 4)
            spd_ok = True if speed is None else float(np.asarray(speed)[t_cross]) >= 1.0
            ego_ok = True if ego_lane_change is None else not bool(np.asarray(ego_lane_change)[t_cross])
            if stay_len >= STAY_FRAMES and X_MIN <= x_cross <= X_MAX and ang_ok and spd_ok and ego_ok:
                events.append({
                    "seq_id": seq_id,
                    "track_id": track_id,
                    "event_type": "cut_in",
                    "t_start_idx": t_start,
                    "t_cross_idx": t_cross,
                    "t_end_idx": min(n - 1, out_idx - 1),
                    "side": "left" if d_arr[t_cross - 1] > 0 else "right",
                    "rule_version": RULE_VERSION,
                    "object_category": int(object_category),
                })
                t = out_idx
                continue
            crossed_through = out_idx < n and v_arr[out_idx] and (d_arr[t_cross - 1] * d_arr[out_idx] < 0)
            reason = "crossing_traffic" if (not ang_ok or crossed_through) else "left_within_1s"
            rejected.append({
                "seq_id": seq_id,
                "track_id": track_id,
                "t_cross_idx": t_cross,
                "reason": reason,
                "x_at_cross": x_cross,
            })
            t = max(t + 1, out_idx)
            continue
        t += 1
    return {"events": events, "rejected": rejected}
'''

_MOCK_AV2_LANES_PY = '''"""Offline sehyun_1130 compatible lane-corridor projection."""
import json
from pathlib import Path
import numpy as np


class LaneMap:
    def __init__(self, path: str | Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.lane_segments = data.get("lane_segments", {})


def ego_segments(ego_pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(ego_pose, dtype=np.float64)
    return pose[:, :2]


def corridor(lane_map: LaneMap, ego_pose: np.ndarray) -> dict:
    segs = list(lane_map.lane_segments.values())
    if segs:
        pts = np.asarray(segs[0]["centerline"], dtype=np.float64)
        width = float(segs[0].get("width", 3.5))
    else:
        pts = ego_segments(ego_pose)
        width = 3.5
    return {"centerline": pts, "width": width}


def project(xy: np.ndarray, corr: dict) -> tuple[np.ndarray, ...]:
    pts = np.asarray(xy, dtype=np.float64)
    line = corr["centerline"]
    n = len(pts)
    d = np.empty(n, dtype=np.float64)
    s_raw = np.empty(n, dtype=np.float64)
    tang = np.empty(n, dtype=np.float64)
    seg_vecs = line[1:] - line[:-1]
    seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])

    for i, (px, py) in enumerate(pts):
        best_dist2 = np.inf
        best_d, best_s, best_t = 0.0, 0.0, 0.0
        for j, (vx, vy) in enumerate(seg_vecs):
            l2 = vx * vx + vy * vy
            if l2 <= 1e-12:
                continue
            dx, dy = px - line[j, 0], py - line[j, 1]
            u = float(np.clip((dx * vx + dy * vy) / l2, 0.0, 1.0))
            qx, qy = line[j, 0] + u * vx, line[j, 1] + u * vy
            dist2 = (px - qx) ** 2 + (py - qy) ** 2
            if dist2 < best_dist2:
                best_dist2 = dist2
                L = seg_lens[j]
                best_d = (vx * (py - qy) - vy * (px - qx)) / L
                best_s = cum_s[j] + u * L
                best_t = float(np.arctan2(vy, vx))
        d[i], s_raw[i], tang[i] = best_d, best_s, best_t

    w = np.full(n, corr["width"], dtype=np.float64)
    on_inter = np.zeros(n, dtype=bool)
    return d, w, tang, on_inter, s_raw
'''

_MOCK_BASELINE_PY = '''"""Offline sehyun_1130 compatible rule baseline."""
VEL_WINDOW = 5
HZ = 10.0
LANE_WIDTH = 3.5
MAX_AHEAD = 30.0
MIN_V_LAT = 0.3
HORIZON_S = 2.5
EPS = 1e-9


def judge(x: float, y: float, v_lat: float | None):
    if v_lat is None or not (0.0 <= x <= MAX_AHEAD):
        return 0, None
    ay = abs(y)
    if not (LANE_WIDTH / 2.0 < ay < 1.5 * LANE_WIDTH):
        return 0, None
    if v_lat < MIN_V_LAT - EPS:
        return 0, None
    ttc = (ay - LANE_WIDTH / 2.0) / v_lat
    return (1, ttc) if ttc <= HORIZON_S + EPS else (0, None)
'''

_MOCK_METRICS_PY = '''"""Offline sehyun_1130 compatible evaluator and CLI."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

HZ = 10.0


def _to_df(rows, cols):
    if rows is None:
        return pd.DataFrame(columns=cols)
    if isinstance(rows, (str, Path)):
        return pd.read_csv(rows)
    if isinstance(rows, pd.DataFrame):
        return rows.copy()
    rows_list = list(rows)
    return pd.DataFrame(rows_list, columns=cols if not rows_list else None)


def evaluate(label_rows, pred_rows, exclude_rows=None, hardneg_rows=None) -> dict:
    labels = _to_df(label_rows, ["seq_id", "track_id", "event_type", "t_start_idx", "t_cross_idx"])
    preds = _to_df(pred_rows, ["seq_id", "track_id", "timestep", "alarm"])
    excludes = _to_df(exclude_rows, ["seq_id", "track_id"])
    hardnegs = _to_df(hardneg_rows, ["seq_id", "track_id", "reason"])

    excl_pairs = set(zip(excludes["seq_id"].astype(str), excludes["track_id"].astype(str))) if len(excludes) else set()
    if len(labels):
        labels = labels[labels["event_type"] == "cut_in"].copy()
        keep = [
            (str(s), str(t)) not in excl_pairs
            for s, t in zip(labels["seq_id"], labels["track_id"])
        ]
        labels = labels[keep]
    if len(preds):
        keep_p = [
            (str(s), str(t)) not in excl_pairs
            for s, t in zip(preds["seq_id"], preds["track_id"])
        ]
        preds = preds[keep_p].copy()
    if len(hardnegs):
        keep_h = [
            (str(s), str(t)) not in excl_pairs
            for s, t in zip(hardnegs["seq_id"], hardnegs["track_id"])
        ]
        hardnegs = hardnegs[keep_h].copy()

    events_by_pair: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    pos_frames: set[tuple[str, str, int]] = set()
    for idx, row in labels.reset_index(drop=True).iterrows():
        key = (str(row["seq_id"]), str(row["track_id"]))
        ts, tc = int(row["t_start_idx"]), int(row["t_cross_idx"])
        events_by_pair.setdefault(key, []).append((idx, ts, tc))
        for tt in range(ts, tc + 1):
            pos_frames.add((key[0], key[1], tt))

    episodes = []
    if len(preds):
        pos_preds = preds[preds["alarm"].astype(int) == 1].sort_values(["seq_id", "track_id", "timestep"])
        for (seq_id, track_id), grp in pos_preds.groupby(["seq_id", "track_id"], sort=False):
            ts_list = grp["timestep"].astype(int).tolist()
            start = prev = ts_list[0]
            for tt in ts_list[1:]:
                if tt == prev + 1:
                    prev = tt
                else:
                    episodes.append((str(seq_id), str(track_id), start, prev))
                    start = prev = tt
            episodes.append((str(seq_id), str(track_id), start, prev))

    caught_events: dict[int, float] = {}
    n_true_ep = 0
    false_ep_pairs: list[tuple[str, str]] = []
    for seq_id, track_id, ep_start, ep_end in episodes:
        matched = False
        for ev_idx, ts, tc in events_by_pair.get((seq_id, track_id), []):
            if ep_end >= ts and ep_start <= tc:
                matched = True
                lead = max(0.0, (tc - max(ep_start, ts)) / HZ)
                if ev_idx not in caught_events:
                    caught_events[ev_idx] = lead
        if matched:
            n_true_ep += 1
        else:
            false_ep_pairs.append((seq_id, track_id))

    n_events = int(len(labels))
    n_ep = len(episodes)
    n_false_ep = n_ep - n_true_ep
    recall = float(len(caught_events) / n_events) if n_events else 0.0
    precision = float(n_true_ep / n_ep) if n_ep else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Frame-level metrics
    tp = fp = fn = tn = 0
    for row in preds.itertuples(index=False):
        is_pos = (str(row.seq_id), str(row.track_id), int(row.timestep)) in pos_frames
        al = int(row.alarm) == 1
        if is_pos and al:
            tp += 1
        elif not is_pos and al:
            fp += 1
        elif is_pos and not al:
            fn += 1
        else:
            tn += 1
    f_prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
    f_rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
    f_f1 = float(2 * f_prec * f_rec / (f_prec + f_rec)) if (f_prec + f_rec) > 0 else 0.0

    leads = list(caught_events.values())
    lead_stats = {
        "mean": float(np.mean(leads)) if leads else None,
        "median": float(np.median(leads)) if leads else None,
        "min": float(np.min(leads)) if leads else None,
        "max": float(np.max(leads)) if leads else None,
        "count": len(leads),
    }

    hn_map: dict[tuple[str, str], str] = {}
    if len(hardnegs):
        for row in hardnegs.itertuples(index=False):
            hn_map[(str(row.seq_id), str(row.track_id))] = str(getattr(row, "reason", "hard_neg"))
    by_reason: dict[str, int] = {}
    hn_fp = 0
    for pair in false_ep_pairs:
        if pair in hn_map:
            hn_fp += 1
            r = hn_map[pair]
            by_reason[r] = by_reason.get(r, 0) + 1

    return {
        "event": {
            "n_cut_in_events": n_events,
            "n_alarm_episodes": n_ep,
            "n_true_alarm_episodes": n_true_ep,
            "n_false_alarm_episodes": n_false_ep,
            "recall": recall,
            "precision": precision,
            "f1": f1,
        },
        "frame": {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "precision": f_prec,
            "recall": f_rec,
            "f1": f_f1,
        },
        "lead_time_s": lead_stats,
        "hard_negatives": {
            "n_false_alarm_episodes_on_hard_negatives": hn_fp,
            "by_reason": by_reason,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("labels_csv")
    parser.add_argument("alarm_csv")
    parser.add_argument("out_dir")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--hard-negatives", dest="hard_negatives", default=None)
    args = parser.parse_args()

    labels = pd.read_csv(args.labels_csv)
    preds = pd.read_csv(args.alarm_csv)
    excl = pd.concat([pd.read_csv(p) for p in args.exclude], ignore_index=True) if args.exclude else None
    hn = pd.read_csv(args.hard_negatives) if args.hard_negatives else None
    result = evaluate(labels, preds, excl, hn)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\\n", encoding="utf-8")


if __name__ == "__main__":
    main()
'''
