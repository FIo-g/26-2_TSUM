"""Lock causal postprocessors on train-3. A rejected winner never touches mf_val."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from tsum.eval.noise_robustness import CACHE, DATA, ROOT, RUNS, require_keys, truth, v2_lock
from tsum.eval.operating_point import _frame_labels_for_non_excluded, fit_platt_calibrator
from tsum.eval.pr_curve import _load_sehyun_ground_truth, _pack_non_excluded_rows
from tsum.models.m6_v2 import DEFAULT_MIN_LEAD_MEAN_S, _curve_seq_set
from tsum.models.m6_v3 import _eval_dev_prob_candidate
from tsum.schema import KEY_COLS

LOCK = ROOT / "dev_selection_lock_v4.json"
CANDIDATES = (
    ("baseline", 1., 1.),
    ("asymmetric", 1., .25),
    ("asymmetric", 1., .5),
    ("asymmetric", .8, .4),
    ("asymmetric", .7, 1.),
    ("peak", 1., .95),
    ("peak", 1., .85),
    ("peak", 1., .7),
)


def transform(frame, method, attack, release):
    if method == "baseline":
        return frame
    if method not in {"asymmetric", "peak"}:
        raise ValueError(method)
    seq, track = [pd.factorize(frame[c])[0] for c in KEY_COLS[:2]]
    ts = frame.timestep.to_numpy(dtype=np.int64)
    order = np.lexsort((ts, track, seq))
    seq, track, ts = seq[order], track[order], ts[order]
    border = np.r_[True, (seq[1:] != seq[:-1]) | (track[1:] != track[:-1]) | (np.diff(ts) != 1)]
    position = np.arange(len(ts)) - np.maximum.accumulate(np.where(border, np.arange(len(ts)), 0))
    value = frame.prob.to_numpy(dtype=np.float64)[order]
    for step in range(1, int(position.max())+1):
        ix = np.flatnonzero(position == step)
        prev, p = value[ix-1], value[ix]
        if method == "peak":
            value[ix] = np.maximum(p, release * prev)
        else:
            alpha = np.where(p >= prev, attack, release)
            value[ix] = alpha * p + (1-alpha) * prev
    out = np.empty_like(value)
    out[order] = value
    return frame.assign(prob=out)


def choose(records, baseline):
    eligible = [r for r in records if r["method"] != "baseline" and
                r["dev_lead_mean"] >= DEFAULT_MIN_LEAD_MEAN_S]
    if not eligible:
        return None, False
    winner = max(eligible, key=lambda r: (r["dev_pr_auc_env"], r["dev_curve_pr_auc_env"], r["dev_lead_mean"]))
    return winner, bool(winner["dev_pr_auc_env"] > baseline)


def apply_record(frame, record):
    return transform(frame, record["method"], record["attack"], record["release"])


def lock_dev():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    v2 = v2_lock()
    baseline = v2["models"]["m6b_v2"]["dev_pr_auc_env"]
    raw = pd.read_parquet(RUNS / "m6b_v2/pred_dev.parquet")
    labels, omit, hard, scorer = truth("dev")
    allowed = set((DATA / "labels/splits/dev_seqs.txt").read_text().splitlines())
    if not set(raw.seq_id.unique()) <= allowed:
        raise ValueError("Selection must use train-3 only")
    curves = _curve_seq_set(CACHE / "train-3")
    pairs = pd.concat([raw, pd.read_csv(labels, dtype={"track_id": str})], ignore_index=True)[
        ["seq_id", "track_id"]].drop_duplicates()
    straight = ROOT / "straight_dev.csv"
    pairs.loc[~pairs.seq_id.isin(curves)].assign(reason="직선장면").to_csv(straight, index=False)
    records = []
    for method, attack, release in CANDIDATES:
        candidate = transform(raw, method, attack, release)
        metrics = _eval_dev_prob_candidate(candidate, labels, omit, [*omit, straight], hard,
                                           scorer, v2["target_high_recall"])
        records.append(dict(method=method, attack=attack, release=release, **metrics))
        print(records[-1], flush=True)
    if not np.isclose(records[0]["dev_pr_auc_env"], baseline, atol=1e-12, rtol=0):
        raise ValueError("Cannot reproduce v2 dev baseline")
    winner, passed = choose(records, baseline)
    lock = dict(split="train-3", target_high_recall=v2["target_high_recall"],
                min_lead_mean=DEFAULT_MIN_LEAD_MEAN_S, v2_m6_dev_pr_auc=baseline,
                promotion_passed=passed, grid_search=records, selected=winner)
    if winner:
        chosen = apply_record(raw, winner)
        events, excluded, _ = _load_sehyun_ground_truth(labels, omit, hard, scorer)
        pair, ts, p, _, seq, trk = _pack_non_excluded_rows(chosen, "prob", excluded)
        lock["platt_calibrator"] = fit_platt_calibrator(
            p, _frame_labels_for_non_excluded(pair, ts, seq, trk, events))
    with LOCK.open("x") as stream:
        json.dump(lock, stream, indent=2, allow_nan=False)
    print("promotion_passed", passed, "sha256", sha256(LOCK.read_bytes()).hexdigest())


def evaluate_once(digest):
    data = LOCK.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Lock hash mismatch")
    lock = json.loads(data)
    winner, passed = choose(lock["grid_search"], v2_lock()["models"]["m6b_v2"]["dev_pr_auc_env"])
    if not (passed and lock["promotion_passed"] and winner == lock["selected"]):
        raise ValueError("Dev gate closed")
    with (ROOT / "v4_val_started").open("x") as f:
        f.write(digest)
    from run_noise_robustness import basis, export

    study, roi = basis()
    frame = pd.read_parquet(RUNS / "m6b_v2/pred_val.parquet")
    require_keys(study.keys.loc[roi], frame)
    p = np.zeros(len(roi))
    p[roi] = apply_record(frame, winner).prob.to_numpy()
    export(study, "v4", pd.DataFrame({"score": p}), {"v4": ("score", winner["thresholds"])}, 0., 0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-lock-sha256")
    args = parser.parse_args()
    if args.evaluate_lock_sha256:
        evaluate_once(args.evaluate_lock_sha256)
    else:
        lock_dev()
