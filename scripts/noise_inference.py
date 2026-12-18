"""Frozen E2 and fold inference. Reuse each actor's temporal token across co-temporal targets."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from noise_inputs import frozen_index, keys, load, make_observations, rebuild_past
from tsum.eval.noise_robustness import (
    DATA, MERGED, PBL, RESTORED, ROOT, SEEDS, SEHYUN, predict_v2, require_keys,
)
from tsum.features.curvature import estimate_ego_kinematics_shard
from tsum.models.m4_rule import load_sehyun_modules
from tsum.schema import E2_FEATURE_COLS, KEY_COLS, OBS_STEPS, bev_obs_mask

CONDITIONS = {
    "clean": (0., 0.),
    "ar1": (1., .95), "ar05": (.5, .95), "ar2": (2., .95),
    "iid1": (1., 0.), "iid05": (.5, 0.), "iid2": (2., 0.),
}


def windows(xy, valid, idx, k, radius):
    """Same stable nearest-neighbor ordering and masks as bevtraj.dataset.make_window."""
    r, tc, a = idx.T
    current = xy[r, :, tc].astype(np.float64)
    ok = bev_obs_mask(current, valid[r, :, tc])
    dist = np.square(current - current[np.arange(len(r)), a, None]).sum(-1)
    dist[~ok | (dist > radius**2)] = np.inf
    dist[np.arange(len(r)), a] = -1
    slots = dist.argsort(axis=1, kind="stable")[:, :k+1]
    pad = ~np.isfinite(np.take_along_axis(dist, slots, axis=1))
    slots[pad] = np.broadcast_to(a[:, None], slots.shape)[pad]
    code = (r[:, None] * xy.shape[2] + tc[:, None]) * xy.shape[1] + slots
    tokens, lookup = np.unique(code.ravel(), return_inverse=True)
    pair, slot = divmod(tokens, xy.shape[1])
    row, time = divmod(pair, xy.shape[2])
    steps = time[:, None] + np.arange(1 - OBS_STEPS, 1)
    obs = xy[row[:, None], slot[:, None], steps]
    mask = bev_obs_mask(obs, valid[row[:, None], slot[:, None], steps])
    obs[~mask] = 0
    return obs, mask, lookup.reshape(code.shape), pad


def summarize(past, predictions, cv, curvature):
    from tsum.features.e2_features import _summarize_e2_batch

    rules = load_sehyun_modules(SEHYUN)["rules"]
    feat, alarms = _summarize_e2_batch(past, predictions, cv, curvature, rules)
    return feat.astype(np.float32), alarms.T


def infer_e2(folder, idx, workers):
    import torch
    from tsum.features.e2_features import _load_pbl_helpers, _load_traj_model

    cls, velocity, _, _ = _load_pbl_helpers(Path.home() / "26-2_PBL")
    from bevtraj.model import make_features

    device = torch.device("cuda")
    models = []
    for seed in SEEDS:
        model, cfg = _load_traj_model(PBL / f"runs/e2-p25-s{seed}/checkpoints/best.ckpt", cls, device)
        models.append(model)
    k = cfg["window"]["neighbors_k"]
    radius = cfg["window"]["neighbor_radius_m"]
    fit = cfg["frozen"]["cv_fit_steps"]
    xy, valid = load("xy", folder), load("valid")
    curvature = estimate_ego_kinematics_shard(load("ego_pose")[:len(xy)])[2]
    embedding = np.empty((len(idx), 192), np.float16)
    features = np.empty((len(idx), len(E2_FEATURE_COLS)), np.float32)
    alarms = np.empty((len(idx), 3), np.int8)
    batch = 4096
    pending = deque()
    start = monotonic()

    def prepare(block):
        obs, mask, lookup, pad = windows(xy, valid, idx[block], k, radius)
        target = lookup[:, 0]
        past = np.where(mask[target, :, None], obs[target], np.nan)
        return obs, mask, lookup, pad, past, velocity(obs[target], mask[target], fit)

    def collect():
        sl, future = pending.popleft()
        features[sl], alarms[sl] = future.result()

    # Only the parent owns CUDA. CPU workers summarize predictions with the original rules.
    with ProcessPoolExecutor(workers) as pool, ThreadPoolExecutor(2) as prep, torch.inference_mode():
        blocks = [slice(lo, min(lo + batch, len(idx))) for lo in range(0, len(idx), batch)]
        for i, pack in enumerate(prep.map(prepare, blocks, buffersize=3)):
            block = blocks[i]
            obs, mask, lookup, pad, past, cv = pack
            obs_t, mask_t, ix, pad_t, cv_t = [torch.as_tensor(x, device=device)
                                             for x in (obs, mask, lookup, pad, cv)]
            preds = []
            for seed, model in enumerate(models):
                x = make_features(obs_t, mask_t, model.input_scale)
                pieces = []
                for lo in range(0, len(x), 8192):
                    cut = slice(lo, lo + 8192)
                    hidden = model.embed(x[cut]) + model.time_position
                    token = model.temporal(hidden, src_key_padding_mask=~mask_t[cut])[:, -1]
                    pieces.append(token.contiguous())
                social = model.social(torch.cat(pieces)[ix], src_key_padding_mask=pad_t)[:, 0]
                if seed == 0:
                    embedding[block] = social.cpu().numpy().astype(np.float16)
                preds.append(cv_t + model.head(social).reshape_as(cv_t))
            r, t, _ = idx[block].T
            pending.append((block, pool.submit(summarize, past, torch.stack(preds).cpu().numpy(),
                                                cv, curvature[r, t])))
            if len(pending) >= 2 * workers:
                collect()
            if (i+1) % 100 == 0:
                print("E2", block.stop, "/", len(idx), round(monotonic()-start, 1), "s", flush=True)
        while pending:
            collect()
    return pd.DataFrame(features, columns=E2_FEATURE_COLS), embedding, alarms


def predict_m6a(frame, embedding):
    import torch
    from tsum.models.m6_mlp import CutInMLP, _TABULAR_COLS, _predict_stream

    tab = frame[list(_TABULAR_COLS)].to_numpy(dtype=np.float32)
    rows = np.arange(len(tab))
    device = torch.device("cuda")
    model = CutInMLP(tab.shape[1] + embedding.shape[1]).to(device)
    total = np.zeros(len(tab))
    for seed in SEEDS:
        prob = np.zeros(len(tab))
        for fold in range(3):
            ck = torch.load(RESTORED / f"fold_{3*seed + fold}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(ck["weights"])
            prob += _predict_stream(model, tab, embedding, rows, ck["mean"].numpy(),
                                    ck["std"].numpy(), device) / 3
        total += prob / len(SEEDS)
    return total


def compare_clean(idx, roi, frame, emb, predictions):
    import pyarrow.parquet as pq

    def read_prefix(path):
        return next(pq.ParquetFile(path).iter_batches(batch_size=len(frame))).to_pandas()

    ref = read_prefix(MERGED / "val_features_v2.parquet")
    require_keys(keys(idx[roi]), ref)
    checks = {}
    for group, cols in (("e2", list(E2_FEATURE_COLS)), ("past", list(frame.columns.difference(
            [*E2_FEATURE_COLS, "m6a_prob"]))), ("m6a", ["m6a_prob"])):
        checks[group] = float(np.max(np.abs(frame[cols].to_numpy() - ref[cols].to_numpy())))
    checks["emb_changed"] = int(np.count_nonzero(emb != load("val_emb", MERGED)[:len(frame)]))
    for model in ["m1", *[f"m3_s{s}" for s in SEEDS]]:
        saved = pd.read_csv(DATA / f"eval/val/m4/alarm_{model}.csv", nrows=len(idx), dtype={"track_id": str})
        require_keys(keys(idx), saved)
        checks[model] = int(np.count_nonzero(predictions[model] != saved.alarm))
    for model in ("m5_v2", "m6b_v2"):
        replay = read_prefix(RESTORED / f"{model}.parquet")
        checks[model] = float(np.max(np.abs(predictions[model][roi] - replay.prob)))
    return checks


def infer(condition, workers=6, limit=None):
    import json

    parity = json.loads((ROOT / "parity.json").read_text())
    print("M6-A replay identical:", parity["bit_identical"], flush=True)
    if condition != "clean" and not (ROOT / "clean/predictions.parquet").exists():
        raise RuntimeError("Run the clean control first")
    scale, rho = CONDITIONS[condition]
    name = condition if limit is None else f"smoke_{limit}_{condition}"
    folder = ROOT / name
    folder.mkdir(exist_ok=False)
    idx = frozen_index(limit)
    start = monotonic()
    seen, roi, m1 = make_observations(folder, idx, scale, rho, limit)
    print("evaluation/visible/ROI", len(idx), seen.sum(), roi.sum(), flush=True)
    if condition == "clean" and not seen.all():
        raise ValueError("Unperturbed BEV gate mismatch")
    frame = rebuild_past(folder, idx[roi], workers)
    print("past", round(monotonic()-start, 2), "s", flush=True)
    e2, emb, alarms = infer_e2(folder, idx[seen], workers)
    take = roi[seen]
    frame = pd.concat([frame, e2.loc[take].reset_index(drop=True)], axis=1)
    emb = emb[take]
    frame["m6a_prob"] = predict_m6a(frame, emb)
    predictions = {"m1": m1, "seen": seen, "roi": roi}
    for seed in SEEDS:
        value = np.zeros(len(idx), np.int8)
        value[seen] = alarms[:, seed]
        predictions[f"m3_s{seed}"] = value
    for model in ("m5_v2", "m6b_v2"):
        p = np.zeros(len(idx))
        p[roi] = predict_v2(frame, model)
        predictions[model] = p
    if condition == "clean":
        checks = compare_clean(idx, roi, frame, emb, predictions)
        print("clean check", checks, flush=True)
        (folder / "control.json").write_text(json.dumps(checks, indent=2))
        if checks["past"] or checks["m1"]:
            raise ValueError("Clean control mismatch")
    pd.DataFrame(predictions).to_parquet(folder / "predictions.parquet", index=False)
    print("finished", name, round(monotonic()-start, 2), "s", flush=True)
