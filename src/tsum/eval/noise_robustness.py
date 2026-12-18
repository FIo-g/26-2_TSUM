"""Fixed inputs and inference for the IPM sensitivity experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tsum.eval.pr_curve import compute_episode_pr_curve
from tsum.schema import E2_FEATURE_COLS, KEY_COLS, PAST_V2_FEATURE_COLS, validate_dev_selection_lock_v2

DATA = Path.home() / "tsum_data"
ROOT = DATA / "noise_robustness_jw"
PBL = Path.home() / "pbl_data"
CACHE = PBL / "cache/mf-a45ff522"
ALARM = PBL / "runs/a1-e2-alarm-val"
SEHYUN = ALARM / "score/sehyun_1130"
MERGED = DATA / "features/merged"
RUNS = DATA / "runs"
SPLITS = DATA / "labels/splits"
RESTORED = ROOT / "restored"
SEEDS = (0, 1, 2)
NOISE_SEED = 20261218
BOOT_SEED = 42


def truth(split):
    if split == "dev":
        return (SPLITS / "labels_dev.csv", [SPLITS / "dev_exclude_frag.csv"],
                SPLITS / "hardneg_dev.csv", SEHYUN)
    if split != "val":
        raise ValueError(split)
    omit = SEHYUN / "채점제외목록"
    return (SEHYUN / "labels_v0.3.1.csv",
            [omit / "t_cross_44미만.csv", omit / "track_fragment_라벨분.csv"],
            SEHYUN / "어려운음성목록.csv", SEHYUN)


def v2_lock():
    return validate_dev_selection_lock_v2(json.loads((DATA / "eval/dev_selection_lock_v2.json").read_text()))


def require_keys(left, right):
    for key in KEY_COLS:
        if not np.array_equal(left[key].to_numpy(), right[key].to_numpy()):
            raise ValueError(f"Misaligned {key}")


def predict_v2(frame, model):
    import lightgbm as lgb

    spec = v2_lock()["models"][model]
    if spec["ema_alpha"] != 1.0 or model not in ("m5_v2", "m6b_v2"):
        raise ValueError("Unexpected v2 lock")
    cols = list(PAST_V2_FEATURE_COLS)
    if model == "m6b_v2":
        cols += [*E2_FEATURE_COLS, "m6a_prob"]
    folder = RUNS / model / f"reg{spec['regime']}_L{spec['num_leaves']}"
    matrix = frame[cols].to_numpy(dtype=np.float32)
    prob = np.zeros(len(matrix))
    for seed in SEEDS:
        booster = lgb.Booster(model_file=str(folder / f"model_s{seed}.txt"))
        if booster.current_iteration() != spec["best_iters"][seed]:
            raise ValueError("Tree count differs from frozen lock")
        prob += booster.predict(matrix, num_threads=8)
    return prob / len(SEEDS)


def difference(reference, replay):
    error = np.abs(np.asarray(reference) - np.asarray(replay))
    if not np.isfinite(error).all():
        raise ValueError("Non-finite prediction")
    return dict(rows=len(error), max_abs=float(error.max()), mean_abs=float(error.mean()),
                changed=int(np.count_nonzero(error)))


def parity():
    """Replay parity on clean features only. All output comparisons are descriptive."""
    for path in (ROOT / "parity.json", RESTORED / "m5_v2.parquet", RESTORED / "m6b_v2.parquet"):
        if path.exists():
            raise FileExistsError(path)
    report = {}
    for name in ("oof_fit", "pred_dev", "pred_val"):
        file = f"m6a_{name}.parquet"
        ref = pd.read_parquet(RUNS / "m6a" / file)
        new = pd.read_parquet(RESTORED / file)
        require_keys(ref, new)
        report[name] = difference(ref.m6a_prob, new.m6a_prob)
        print(name, report[name], flush=True)
    original = json.loads((RUNS / "m6a/m6a_metrics.json").read_text())
    replay = json.loads((RESTORED / "m6a_metrics.json").read_text())
    report["epochs_match"] = original["best_epochs"] == replay["best_epochs"]
    report["oof_fit"].update(ap=original["oof_ap"], replay_ap=replay["oof_ap"],
                             delta_ap=replay["oof_ap"] - original["oof_ap"])
    labels, excl, hard, scorer = truth("val")

    def compare_auc(key, left, right):
        require_keys(left, right)
        report[key].update(difference(left.prob, right.prob))
        # The benchmark pads outside ROI with zeros. Grid and episodes only use p >= 0.001.
        a, b = [compute_episode_pr_curve(labels, p, excl, hard, scorer)[1] for p in (left, right)]
        report[key].update(auc=a, replay_auc=b, delta_auc=b - a)
        print(key, report[key], flush=True)

    compare_auc("pred_val", ref, new)
    features = pd.read_parquet(MERGED / "val_features_v2.parquet")
    require_keys(features, new)
    features["m6a_prob"] = new.m6a_prob.to_numpy()
    for model in ("m5_v2", "m6b_v2"):
        report[model] = {}
        pred = features[list(KEY_COLS)].assign(prob=predict_v2(features, model))
        compare_auc(model, pd.read_parquet(RUNS / model / "pred_val.parquet"), pred)
        pred.to_parquet(RESTORED / f"{model}.parquet", index=False)
    report["bit_identical"] = all(report[k]["changed"] == 0 for k in
                                  ("oof_fit", "pred_dev", "pred_val", "m6b_v2", "m5_v2"))
    with (ROOT / "parity.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


def radial_median(distance):
    """Log-linear through IPM bin midpoints, capped at the last bin's far edge."""
    r = np.clip(distance, 0., 35.)
    return .42 * np.exp(np.log(1.03 / .42) * (r - 27.5) / 5.)


def perturb(xy, valid, scale, rho, first_row=0, seed=NOISE_SEED):
    """Draw once per track and frame in ego coordinates, shared by overlapping windows."""
    if not 0 <= rho < 1 or not np.isfinite(scale) or scale < 0:
        raise ValueError("Invalid noise parameters")
    out = xy.copy()
    if scale == 0:
        return out
    for i in range(len(xy)):
        # Separate streams make the result invariant to chunk boundaries and worker order.
        rng = np.random.default_rng([seed, first_row + i])
        z = rng.standard_normal(xy[i].shape)
        if rho:
            from scipy.signal import lfilter

            z[:, 1:] *= np.sqrt(1. - rho**2)
            z = lfilter([1.], [1., -rho], z, axis=1)
        ok = valid[i]
        points = xy[i][ok].astype(np.float64)
        # For independent Gaussian x/y, the radial median is sigma * sqrt(2 log 2).
        sigma = radial_median(np.linalg.norm(points, axis=-1)) / np.sqrt(2 * np.log(2))
        out[i][ok] = points + z[ok] * (scale * sigma[:, None])
    return out
