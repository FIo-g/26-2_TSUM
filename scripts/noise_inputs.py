"""Rebuild v2 inputs from perturbed observations, without changing the frozen evaluation keys."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from tsum.eval.noise_robustness import ALARM, CACHE, SEHYUN, perturb, require_keys
from tsum.features.past_features_v2 import build_past_v2_feature_table
from tsum.models.m4_rule import _score_m1_baseline
from tsum.schema import KEY_COLS, OBS_STEPS, PAST_V2_FEATURE_COLS, bev_obs_mask, roi_mask

SHARD = CACHE / "val"


def load(name, folder=SHARD):
    return np.load(folder / f"{name}.npy", mmap_mode="r")


def frozen_index(limit=None):
    raw = load("index", ALARM / "alarm/val")
    if limit is not None:
        raw = raw[:np.searchsorted(raw[:, 0], limit)]
    meta = load("agent_meta")
    idx = raw[meta[raw[:, 0], raw[:, 2], 1] != 0].copy()
    idx[:, 1] += OBS_STEPS - 1
    return idx


def ids():
    seq = pd.read_parquet(SHARD / "seq_ids.parquet").sort_values("row")
    tracks = pd.read_parquet(SHARD / "track_ids.parquet")
    lut = np.full(load("valid").shape[:2], "", dtype=object)
    lut[tracks.row, tracks.slot] = tracks.track_id.astype(str)
    return seq.seq_id.to_numpy(), lut


def keys(idx):
    seq, tracks = ids()
    r, t, a = idx.T
    return pd.DataFrame(dict(seq_id=seq[r], track_id=tracks[r, a], timestep=t.astype(np.int64)))


def eligible(xy, valid, idx):
    r, t, a = idx.T
    mask = bev_obs_mask(xy, valid)
    counts = np.pad(mask.cumsum(axis=2, dtype=np.int16), ((0, 0), (0, 0), (1, 0)))
    enough = counts[r, a, t+1] - counts[r, a, t+1-OBS_STEPS] >= 10
    observed = mask[r, a, t] & enough
    return observed, observed & roi_mask(*xy[r, a, t].T, valid[r, a, t])


def make_observations(folder, idx, scale, rho, limit=None):
    src, valid = load("rel_xy")[:limit], load("valid")[:limit]
    out = np.lib.format.open_memmap(folder / "xy.npy", mode="w+", shape=src.shape, dtype=src.dtype)
    seen, roi = np.zeros((2, len(idx)), dtype=bool)
    for start in range(0, len(src), 256):
        rows = slice(start, start + 256)
        out[rows] = perturb(src[rows], valid[rows], scale, rho, first_row=start)
        lo, hi = np.searchsorted(idx[:, 0], [start, start + 256])
        local = idx[lo:hi].copy()
        local[:, 0] -= start
        seen[lo:hi], roi[lo:hi] = eligible(out[rows], valid[rows], local)
    out.flush()
    m1 = _score_m1_baseline(out, valid, *idx.T, SEHYUN)
    m1[~seen] = 0
    return seen, roi, m1


def past_block(args):
    """Compact away non-vehicle slots only for the vehicle-only past feature builder."""
    folder, group, position, idx, seq, tids = args
    meta = load("agent_meta")[group]
    keep = np.isin(meta[..., 0], (0, 4)) & (meta[..., 1] != 0)
    row, old = np.nonzero(keep)
    remap = keep.cumsum(axis=1) - 1
    slot = remap[row, old]
    want = pd.DataFrame(dict(seq_id=seq[idx[:, 0]], track_id=tids[idx[:, 0], idx[:, 2]], timestep=idx[:, 1]))
    idx[:, 2] = remap[idx[:, 0], idx[:, 2]]
    with TemporaryDirectory(dir=folder) as tmp:
        d = Path(tmp)
        for name, source in (("rel_xy", load("xy", folder)), ("valid", load("valid")),
                             ("agent_meta", load("agent_meta"))):
            arr = np.zeros((len(group), slot.max() + 1, *source.shape[2:]), dtype=source.dtype)
            arr[row, slot] = source[group[row], old]
            np.save(d / f"{name}.npy", arr)
        np.save(d / "ego_pose.npy", load("ego_pose")[group])
        pd.DataFrame(dict(row=np.arange(len(group)), seq_id=seq)).to_parquet(d / "seq_ids.parquet")
        pd.DataFrame(dict(row=row, slot=slot, track_id=tids[row, old])).to_parquet(d / "track_ids.parquet")
        frame = pd.read_parquet(build_past_v2_feature_table(d, idx, d / "past.parquet"))
        require_keys(want, frame)
        return position, frame[list(PAST_V2_FEATURE_COLS)].to_numpy(dtype=np.float32)


def rebuild_past(folder, idx, workers):
    meta = load("agent_meta")
    seq, tids = ids()
    count = (np.isin(meta[..., 0], (0, 4)) & (meta[..., 1] != 0)).sum(1)
    scenes = np.unique(idx[:, 0])
    scenes = scenes[count[scenes].argsort(kind="stable")]
    values = np.empty((len(idx), len(PAST_V2_FEATURE_COLS)), np.float32)

    def blocks():
        for start in range(0, len(scenes), 512):
            group = scenes[start:start+512]
            inverse = np.full(len(meta), -1, dtype=np.int32)
            inverse[group] = np.arange(len(group))
            local = inverse[idx[:, 0]]
            pos = np.flatnonzero(local >= 0)
            sub = idx[pos].copy()
            sub[:, 0] = local[pos]
            yield folder, group, pos, sub, seq[group], tids[group]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pos, feats in pool.map(past_block, blocks()):
            values[pos] = feats
    return pd.DataFrame(values, columns=PAST_V2_FEATURE_COLS)
