"""Strictly causal ego kinematics estimation and smooth circular-arc lateral transform."""
from __future__ import annotations

import math

import numpy as np

from tsum.schema import HZ, KAPPA_ABS_MAX

_MIN_SPEED_MPS: float = 1.5
_SMALL_KAPPA: float = 1e-4


def estimate_ego_kinematics(
    ego_pose: np.ndarray,
    tc: int,
    window_steps: int = 10,
) -> tuple[float, float, float]:
    """Estimate causal `(v_ego, omega_ego, kappa)` at `tc` using only `ego_pose[:tc + 1]`."""
    pose = np.asarray(ego_pose, dtype=np.float64)
    if pose.ndim != 2 or pose.shape[1] < 3 or tc < 0:
        return 0.0, 0.0, 0.0
    end = min(pose.shape[0], int(tc) + 1)
    start = max(0, int(tc) - int(window_steps))
    if end - start < 2:
        return 0.0, 0.0, 0.0

    win = pose[start:end, :3]
    finite = np.isfinite(win).all(axis=1)
    if int(finite.sum()) < 2:
        return 0.0, 0.0, 0.0

    pts = win[finite, :2]
    headings = np.unwrap(win[finite, 2])
    ts = np.arange(start, end, dtype=np.float64)[finite] / HZ
    dt = float(ts[-1] - ts[0])
    if dt <= 0.0:
        return 0.0, 0.0, 0.0

    step_dists = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    v_ego = float(step_dists.sum() / dt)

    t_c = ts - ts.mean()
    denom = float(np.dot(t_c, t_c))
    omega_ego = float(np.dot(t_c, headings - headings.mean()) / denom) if denom > 0.0 else 0.0

    if not (math.isfinite(v_ego) and math.isfinite(omega_ego)):
        return 0.0, 0.0, 0.0
    if v_ego < _MIN_SPEED_MPS:
        return v_ego, omega_ego, 0.0

    kappa = float(np.clip(omega_ego / v_ego, -KAPPA_ABS_MAX, KAPPA_ABS_MAX))
    return v_ego, omega_ego, kappa


def _kinematics_finite_batch(win: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized kinematics for finite `(B, W, 3)` windows with `W >= 2`."""
    w = win.shape[1]
    dt = (w - 1) / HZ
    dx = np.diff(win[:, :, 0], axis=1)
    dy = np.diff(win[:, :, 1], axis=1)
    v_ego = np.hypot(dx, dy).sum(axis=1) / dt

    unwrapped = np.unwrap(win[:, :, 2], axis=1)
    t_sec = np.arange(w, dtype=np.float64) / HZ
    t_c = t_sec - t_sec.mean()
    denom = float(np.dot(t_c, t_c))
    omega_ego = ((unwrapped - unwrapped.mean(axis=1, keepdims=True)) * t_c).sum(axis=1) / denom

    v_safe = np.where(v_ego >= _MIN_SPEED_MPS, v_ego, 1.0)
    kappa = np.where(v_ego < _MIN_SPEED_MPS, 0.0, np.clip(omega_ego / v_safe, -KAPPA_ABS_MAX, KAPPA_ABS_MAX))
    return v_ego, omega_ego, kappa


def estimate_ego_kinematics_shard(
    ego_pose_shard: np.ndarray,
    window_steps: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute causal `(S, T)` arrays of `(v_ego, omega_ego, kappa)` for a shard."""
    pose = np.asarray(ego_pose_shard, dtype=np.float64)
    n_seq, n_steps, _ = pose.shape
    v_out = np.zeros((n_seq, n_steps), dtype=np.float64)
    w_out = np.zeros((n_seq, n_steps), dtype=np.float64)
    k_out = np.zeros((n_seq, n_steps), dtype=np.float64)

    for tc in range(1, n_steps):
        start = max(0, tc - int(window_steps))
        win = pose[:, start : tc + 1, :3]
        ok = np.isfinite(win).all(axis=(1, 2))
        if ok.any():
            v_ok, w_ok, k_ok = _kinematics_finite_batch(win[ok])
            v_out[ok, tc] = v_ok
            w_out[ok, tc] = w_ok
            k_out[ok, tc] = k_ok
        if not ok.all():
            for s in np.flatnonzero(~ok):
                v_out[s, tc], w_out[s, tc], k_out[s, tc] = estimate_ego_kinematics(pose[s], tc, window_steps)
    return v_out, w_out, k_out


def estimate_ego_kinematics_rows(
    ego_pose_rows: np.ndarray,
    tc_arr: np.ndarray,
    window_steps: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized causal kinematics for `(N, T, 3)` per-window ego poses at `tc_arr`."""
    poses = np.asarray(ego_pose_rows, dtype=np.float64)
    tcs = np.asarray(tc_arr, dtype=np.int64)
    n = len(tcs)
    v_out = np.zeros(n, dtype=np.float64)
    w_out = np.zeros(n, dtype=np.float64)
    k_out = np.zeros(n, dtype=np.float64)

    for tc in np.unique(tcs):
        if tc < 1 or tc >= poses.shape[1]:
            for i in np.flatnonzero(tcs == tc):
                v_out[i], w_out[i], k_out[i] = estimate_ego_kinematics(poses[i], int(tc), window_steps)
            continue
        idx = np.flatnonzero(tcs == tc)
        start = max(0, int(tc) - int(window_steps))
        win = poses[idx, start : int(tc) + 1, :3]
        ok = np.isfinite(win).all(axis=(1, 2))
        if ok.any():
            v_ok, w_ok, k_ok = _kinematics_finite_batch(win[ok])
            ok_idx = idx[ok]
            v_out[ok_idx] = v_ok
            w_out[ok_idx] = w_ok
            k_out[ok_idx] = k_ok
        if not ok.all():
            for i in idx[~ok]:
                v_out[i], w_out[i], k_out[i] = estimate_ego_kinematics(poses[i], int(tc), window_steps)
    return v_out, w_out, k_out


def to_curved_lateral(
    x: np.ndarray | float,
    y: np.ndarray | float,
    kappa: float | np.ndarray,
) -> np.ndarray:
    """Transform ego-frame `(x, y)` to signed circular-arc lateral distance `y_curv`.

    Uses second-order Taylor approximation for `|kappa| < 1e-4` and the exact smooth
    circular arc across the full ROI for `|kappa| >= 1e-4` (no piecewise jump).
    """
    x_arr, y_arr, k_arr = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(kappa, dtype=np.float64),
    )
    small = np.abs(k_arr) < _SMALL_KAPPA
    k_safe = np.where(small, 1.0, k_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        y_taylor = y_arr - 0.5 * k_arr * (x_arr ** 2)
        radius = 1.0 / k_safe
        r_dist = np.hypot(x_arr, y_arr - radius)
        y_arc = np.where(k_safe > 0.0, radius - r_dist, r_dist + radius)
    return np.asarray(np.where(small, y_taylor, y_arc), dtype=np.float64)
