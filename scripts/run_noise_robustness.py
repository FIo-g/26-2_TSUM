"""Run the frozen controls and perturbation study one guarded condition at a time."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from noise_inference import CONDITIONS, infer
from noise_inputs import SHARD, frozen_index, keys
from tsum.eval.noise_metrics import EpisodeStudy, summarize_draws
from tsum.eval.noise_robustness import (
    DATA, MERGED, RESTORED, ROOT, RUNS, SEEDS, parity, require_keys, truth, v2_lock,
)
from tsum.models.m6_v2 import _curve_seq_set
from tsum.schema import KEY_COLS


def basis():
    idx = frozen_index()
    base = keys(idx)
    flags = pd.read_parquet(MERGED / "val_features_v2.parquet", columns=[*KEY_COLS, "v_abs_10"])
    from noise_inputs import load
    from tsum.schema import roi_mask

    r, t, a = idx.T
    keep = roi_mask(*load("rel_xy")[r, a, t].T, load("valid")[r, a, t])
    require_keys(base.loc[keep], flags)
    stationary = np.zeros(len(idx), bool)
    stationary[keep] = flags.v_abs_10.to_numpy() < .5
    study = EpisodeStudy(base, truth("val"), _curve_seq_set(SHARD), stationary)
    return study, keep


def controls(study, keep, restored):
    out = {}
    if not restored:
        for k in ["m1", *[f"m3_s{s}" for s in SEEDS]]:
            saved = pd.read_csv(DATA / f"eval/val/m4/alarm_{k}.csv", dtype={"track_id": str})
            require_keys(study.keys, saved)
            out[k] = saved.alarm.to_numpy()
    for model in ("m5_v2", "m6b_v2"):
        file = RESTORED / f"{model}.parquet" if restored else RUNS / model / "pred_val.parquet"
        saved = pd.read_parquet(file)
        require_keys(study.keys.loc[keep], saved)
        out[model] = np.zeros(len(keep))
        out[model][keep] = saved.prob.to_numpy()
    return pd.DataFrame(out)


def evaluate(study, pred, models):
    if len(pred) != len(study.keys):
        raise ValueError("Incomplete evaluation index")
    draws = {}
    if "m1" in pred:
        draws["M1"] = study.point(pred.m1.to_numpy() > 0)
        seeds = [study.point(pred[f"m3_s{s}"].to_numpy() > 0) for s in SEEDS]
        for s, result in enumerate(seeds):
            draws[f"M3-s{s}"] = result
        draws["M3"] = {key: np.mean([s[key] for s in seeds], axis=0) for key in seeds[0]}
    for name, (key, thresholds) in models.items():
        prob = pred[key].to_numpy()
        if not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
            raise ValueError("Probability out of bounds")
        auc = study.auc(prob)
        for label, op in (("HR", "op_high_recall"), ("Balanced", "op_balanced")):
            point = study.point(prob >= thresholds[op])
            draws[f"{name}-{label}"] = dict(point, pr_auc_env=auc)
    return draws


def export(study, name, pred, models, scale, rho):
    draws = evaluate(study, pred, models)
    source = "frozen" if name == "frozen" else "restored M6-A"
    if name == "restored" or name in CONDITIONS:
        identical = json.loads((ROOT / "parity.json").read_text())["bit_identical"]
        if name in CONDITIONS:
            control = json.loads((ROOT / "clean/control.json").read_text())
            identical = identical and not (control["m6a"] or control["m6b_v2"])
        if not identical:
            source += " (not bit-identical)"
    results = []
    for model, group in draws.items():
        results.append(dict(condition=name, scale=scale, rho=rho, model=model,
                            m6a=source if model.startswith("M6-v2") else "",
                            n_scenarios=study.n, n_events=study.events[0], n_windows=len(pred),
                            visible=int(pred.seen.sum()) if "seen" in pred else len(pred),
                            **summarize_draws(group)))
    df = pd.DataFrame(results)
    df.to_csv(ROOT / f"{name}.csv", index=False, mode="x")
    print(df.filter(items=["model", "pr_auc_env", "recall", "precision", "f1", "fp",
                           "curve_fp", "stationary_fp"]).to_string(index=False), flush=True)
    np.savez(ROOT / f"{name}_draws.npz", **{
        f"{model}.{metric}": values for model, group in draws.items() for metric, values in group.items()
    })


def score(names):
    study, keep = basis()
    for name in names:
        print("score", name, flush=True)
        if name in ("frozen", "restored"):
            pred = controls(study, keep, name == "restored")
            scale, rho = 0., 0.
        else:
            pred = pd.read_parquet(ROOT / name / "predictions.parquet")
            scale, rho = CONDITIONS[name]
        models = {label: (key, v2_lock()["models"][key]["thresholds"])
                  for label, key in (("M5-v2", "m5_v2"), ("M6-v2", "m6b_v2"))}
        export(study, name, pred, models, scale, rho)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("parity")
    build = sub.add_parser("infer")
    build.add_argument("condition", choices=CONDITIONS)
    build.add_argument("--workers", type=int, default=6)
    build.add_argument("--limit", type=int)
    metric = sub.add_parser("score")
    metric.add_argument("conditions", nargs="+", choices=["frozen", "restored", *CONDITIONS])
    args = parser.parse_args()
    if args.command == "parity":
        parity()
    elif args.command == "infer":
        infer(args.condition, args.workers, args.limit)
    else:
        score(args.conditions)


if __name__ == "__main__":
    main()
