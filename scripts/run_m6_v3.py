"""CLI runner for Phase-2 M6-A-v2 (251d MLP) retrain and M6-v3 multi-family stacker."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tsum.eval.case_plots import plot_error_cases  # noqa: E402
from tsum.eval.error_taxonomy import classify_error_and_success_cases  # noqa: E402
from tsum.eval.operating_point import (  # noqa: E402
    _write_table_pair,
    evaluate_model_subsets,
    generate_final_tables_and_figures,
)
from tsum.eval.pr_curve import compute_episode_pr_curve  # noqa: E402
from tsum.models.m5_lgbm import _normalize_series  # noqa: E402
from tsum.models.m6_mlp import train_m6a_oof_and_predict  # noqa: E402
from tsum.models.m6_v2 import audit_stationary_fp  # noqa: E402
from tsum.models.m6_v3 import tune_and_lock_v3_on_dev  # noqa: E402
from tsum.schema import (  # noqa: E402
    E2_FEATURE_COLS,
    KEY_COLS,
    PAST_V2_FEATURE_COLS,
    T_CROSS_MAIN_MIN,
    validate_dev_selection_lock_v3,
)
from tsum.webapp_export import export_webapp_bundle  # noqa: E402

# Reuse path helpers directly from run_m6_v2 to keep one single source of truth
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_m6_v2 import (  # noqa: E402
    _find_val_alarm_csv,
    _load_full_val_keys,
    _nfc_file,
    _prob_to_full_val_df,
    _resolve_val_paths,
)

STAGES: tuple[str, ...] = ("m6a_v2", "train_dev_v3", "val_freeze_v3", "post_v3")


def _attach_prob_col(base_df: pd.DataFrame, prob_pq: Path, col_name: str) -> pd.DataFrame:
    p_df = pd.read_parquet(prob_pq)
    src = col_name if col_name in p_df.columns else "prob"
    if len(base_df) == len(p_df):
        b_seq = _normalize_series(base_df["seq_id"]).reset_index(drop=True)
        p_seq = _normalize_series(p_df["seq_id"]).reset_index(drop=True)
        b_trk = _normalize_series(base_df["track_id"]).reset_index(drop=True)
        p_trk = _normalize_series(p_df["track_id"]).reset_index(drop=True)
        b_ts = pd.to_numeric(base_df["timestep"], errors="raise").astype(np.int64).reset_index(drop=True)
        p_ts = pd.to_numeric(p_df["timestep"], errors="raise").astype(np.int64).reset_index(drop=True)
        if b_seq.equals(p_seq) and b_trk.equals(p_trk) and b_ts.equals(p_ts):
            out = base_df.copy()
            out[col_name] = p_df[src].to_numpy(dtype=np.float32)
            return out
    out = base_df.copy()
    out["seq_id"] = _normalize_series(out["seq_id"]).astype("string")
    out["track_id"] = _normalize_series(out["track_id"]).astype("string")
    out["timestep"] = pd.to_numeric(out["timestep"], errors="raise").astype(np.int64)
    p_sub = p_df[[*KEY_COLS, src]].copy()
    p_sub["seq_id"] = _normalize_series(p_sub["seq_id"]).astype("string")
    p_sub["track_id"] = _normalize_series(p_sub["track_id"]).astype("string")
    p_sub["timestep"] = pd.to_numeric(p_sub["timestep"], errors="raise").astype(np.int64)
    return out.merge(p_sub.rename(columns={src: col_name}), on=list(KEY_COLS), how="inner", validate="one_to_one", sort=False)


def _run_m6a_v2(
    tsum_root: Path,
    seeds: tuple[int, ...],
    epochs: int,
    device: str,
    skip_gpu_idle_check: bool,
) -> dict[str, Path]:
    if not skip_gpu_idle_check and device == "cuda":
        res = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "check_gpu_idle.sh")], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"GPU idle check failed: {res.stderr or res.stdout}")
    merged_dir = tsum_root / "features" / "merged"
    split_dir = tsum_root / "labels" / "splits"
    fit_df = pd.read_parquet(merged_dir / "fit_features_v2.parquet")
    dev_df = pd.read_parquet(merged_dir / "dev_features_v2.parquet")
    val_df = pd.read_parquet(merged_dir / "val_features_v2.parquet")
    fit_emb = np.load(merged_dir / "fit_emb.npy", mmap_mode="r")
    dev_emb = np.load(merged_dir / "dev_emb.npy", mmap_mode="r")
    val_emb = np.load(merged_dir / "val_emb.npy", mmap_mode="r")

    return train_m6a_oof_and_predict(
        fit_df=fit_df,
        fit_emb=fit_emb,
        labels_fit_csv=split_dir / "labels_fit.csv",
        dev_df=dev_df,
        dev_emb=dev_emb,
        val_df=val_df,
        val_emb=val_emb,
        out_dir=tsum_root / "runs" / "m6a_v2",
        hardneg_fit_csv=(split_dir / "hardneg_fit.csv") if (split_dir / "hardneg_fit.csv").is_file() else None,
        neg_ratio=30,
        seeds=seeds,
        n_folds=3,
        epochs=epochs,
        device=device,
        tabular_cols=(*PAST_V2_FEATURE_COLS, *E2_FEATURE_COLS),
        regime="B",
        prob_col_name="m6a_v2_prob",
        file_prefix="m6a_v2",
    )


def _run_train_dev_v3(
    cfg: dict[str, Any],
    tsum_root: Path,
    paths: dict[str, Path | None],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    v2_lock_p = tsum_root / "eval" / "dev_selection_lock_v2.json"
    if not v2_lock_p.is_file():
        raise FileNotFoundError(f"Missing dev_selection_lock_v2.json: {v2_lock_p}")
    v2_lock = json.loads(v2_lock_p.read_text(encoding="utf-8"))
    dev_m3_recall = float(v2_lock["dev_m3_recall"])
    v2_m6_dev_pr_auc = float(v2_lock["models"]["m6b_v2"]["dev_pr_auc_env"])

    merged_dir = tsum_root / "features" / "merged"
    m6a_v2_dir = tsum_root / "runs" / "m6a_v2"
    fit_df = _attach_prob_col(pd.read_parquet(merged_dir / "fit_features_v2.parquet"), m6a_v2_dir / "m6a_v2_oof_fit.parquet", "m6a_v2_prob")
    dev_df = _attach_prob_col(pd.read_parquet(merged_dir / "dev_features_v2.parquet"), m6a_v2_dir / "m6a_v2_pred_dev.parquet", "m6a_v2_prob")
    val_df = _attach_prob_col(pd.read_parquet(merged_dir / "val_features_v2.parquet"), m6a_v2_dir / "m6a_v2_pred_val.parquet", "m6a_v2_prob")

    split_dir = tsum_root / "labels" / "splits"
    dev_excl = [split_dir / "dev_exclude_frag.csv"] if (split_dir / "dev_exclude_frag.csv").is_file() else []
    dev_shard_name = f"train-{cfg.get('split', {}).get('dev_prefixes', ['3'])[0]}"
    assert paths["cache_root"] is not None and paths["sehyun_dir"] is not None

    return tune_and_lock_v3_on_dev(
        fit_df=fit_df,
        dev_df=dev_df,
        val_df=val_df,
        labels_fit_csv=split_dir / "labels_fit.csv",
        hardneg_fit_csv=(split_dir / "hardneg_fit.csv") if (split_dir / "hardneg_fit.csv").is_file() else None,
        labels_dev_csv=split_dir / "labels_dev.csv",
        exclude_dev_csvs=dev_excl,
        hardneg_dev_csv=(split_dir / "hardneg_dev.csv") if (split_dir / "hardneg_dev.csv").is_file() else None,
        dev_shard_path=paths["cache_root"] / dev_shard_name,
        sehyun_dir=paths["sehyun_dir"],
        dev_m3_recall=dev_m3_recall,
        v2_m6_dev_pr_auc=v2_m6_dev_pr_auc,
        runs_root=tsum_root / "runs",
        out_lock_json=tsum_root / "eval" / "dev_selection_lock_v3.json",
        seeds=seeds,
    )


def _run_val_freeze_v3(
    cfg: dict[str, Any],
    tsum_root: Path,
    paths: dict[str, Path | None],
    results_dir: Path,
    n_boot: int,
) -> dict[str, Any]:
    lock_path = tsum_root / "eval" / "dev_selection_lock_v3.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"Missing dev_selection_lock_v3.json: {lock_path}")
    lock = validate_dev_selection_lock_v3(json.loads(lock_path.read_text(encoding="utf-8")))

    val_shard_name = str(cfg.get("split", {}).get("val_split", "val"))
    assert paths["cache_root"] is not None and paths["sehyun_dir"] is not None and paths["val_labels"] is not None
    val_shard = paths["cache_root"] / val_shard_name
    val_labels = paths["val_labels"]
    val_hardneg = paths["val_hardneg"]
    excl_dir = paths["val_exclude_dir"]
    sehyun_dir = paths["sehyun_dir"]

    base_keys = _load_full_val_keys(tsum_root)
    eval_v3_dir = tsum_root / "eval" / "val_v3"
    eval_v3_dir.mkdir(parents=True, exist_ok=True)

    full_probs: dict[str, pd.DataFrame] = {
        "m6a_v2": _prob_to_full_val_df(base_keys, pd.read_parquet(tsum_root / "runs/m6a_v2/m6a_v2_pred_val.parquet")),
        "lgbm_v3": _prob_to_full_val_df(base_keys, pd.read_parquet(tsum_root / "runs/lgbm_v3/pred_val.parquet")),
        "hgb_v3": _prob_to_full_val_df(base_keys, pd.read_parquet(tsum_root / "runs/hgb_v3/pred_val.parquet")),
        "m6_v3": _prob_to_full_val_df(base_keys, pd.read_parquet(tsum_root / "runs/m6_v3/pred_val.parquet")),
    }

    eval_specs: list[tuple[str, str, str, bool]] = [
        ("M6-A-v2 (251d MLP) @ Op-HighRecall", "m6a_v2", "op_high_recall", True),
        ("LGBM-v3 (w/ M6-A-v2) @ Op-HighRecall", "lgbm_v3", "op_high_recall", True),
        ("HGB-v3 (w/ M6-A-v2) @ Op-HighRecall", "hgb_v3", "op_high_recall", True),
        ("M6-v3 (Stack) @ Op-HighRecall", "m6_v3", "op_high_recall", True),
        ("M6-v3 (Stack) @ Op-Balanced", "m6_v3", "op_balanced", False),
    ]

    v3_rows: list[dict[str, Any]] = []
    v3_audit_alarms: dict[str, pd.DataFrame] = {}
    for display_name, m_key, op_key, include_prob in eval_specs:
        th = float(lock["models"][m_key]["thresholds"][op_key])
        p_df = full_probs[m_key]
        a_df = p_df[list(KEY_COLS)].assign(alarm=(p_df["prob"].to_numpy() >= th).astype(np.int8))
        rows = evaluate_model_subsets(
            display_name, a_df, p_df if include_prob else None,
            val_shard, val_labels, excl_dir, val_hardneg, sehyun_dir,
            with_ci=True, n_boot=n_boot, seed=42,
        )
        v3_rows.extend(rows)
        if m_key == "m6_v3":
            v3_audit_alarms[display_name] = a_df

    # Preserve v1 + v2 rows cleanly without touching v1 or v2 summary CSVs
    prev_csv = tsum_root / "eval/val_v2/val_eval_summary_v2.csv"
    if not prev_csv.is_file():
        prev_csv = tsum_root / "eval/val/val_eval_summary.csv"
    v3_df = pd.DataFrame(v3_rows)
    if prev_csv.is_file():
        prev_df = pd.read_csv(prev_csv)
        prev_clean = prev_df[~prev_df["model"].isin(set(v3_df["model"]))].copy()
        combined_df = pd.concat([prev_clean, v3_df], ignore_index=True)
    else:
        combined_df = v3_df

    combined_csv = eval_v3_dir / "val_eval_summary_v3.csv"
    combined_df.to_csv(combined_csv, index=False)

    early_csv = _nfc_file(excl_dir, "t_cross_44미만.csv") if excl_dir else None
    frag_csv = _nfc_file(excl_dir, "track_fragment_라벨분.csv") if excl_dir else None
    main_excl = [p for p in (early_csv, frag_csv) if p is not None]

    curves_dict: dict[str, pd.DataFrame] = {}
    for label, pq in (
        ("M5 (v1)", tsum_root / "runs/m5/pred_val_mean.parquet"),
        ("M6 (v1)", tsum_root / "runs/m6b/pred_val_mean.parquet"),
        ("M5-v2", tsum_root / "runs/m5_v2/pred_val.parquet"),
        ("M6-v2", tsum_root / "runs/m6b_v2/pred_val.parquet"),
    ):
        if pq.is_file():
            curves_dict[label], _, _ = compute_episode_pr_curve(
                val_labels, _prob_to_full_val_df(base_keys, pd.read_parquet(pq)), main_excl, val_hardneg, sehyun_dir
            )
    curves_dict["M6-v3 (Stack)"], _, _ = compute_episode_pr_curve(
        val_labels, full_probs["m6_v3"], main_excl, val_hardneg, sehyun_dir
    )

    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    generate_final_tables_and_figures(combined_csv, curves_dict, tables_dir, figures_dir)

    # Append M6-v3 rows to stationary_fp_audit preserving v1/v2 rows
    val_v2_feat = pd.read_parquet(
        tsum_root / "features/merged/val_features_v2.parquet", columns=[*KEY_COLS, "v_abs_10"]
    )
    new_audit = audit_stationary_fp(v3_audit_alarms, val_v2_feat, val_labels, main_excl, sehyun_dir)
    prev_audit_csv = tsum_root / "eval/val_v2/stationary_fp_audit.csv"
    if prev_audit_csv.is_file():
        prev_audit = pd.read_csv(prev_audit_csv)
        prev_audit = prev_audit[~prev_audit["model"].isin(set(new_audit["model"]))]
        audit_df = pd.concat([prev_audit, new_audit], ignore_index=True)
    else:
        audit_df = new_audit
    _write_table_pair(audit_df, tables_dir / "stationary_fp_audit", "Stationary-Vehicle (v_abs < 0.5 m/s) False Alarm Audit")
    audit_df.to_csv(eval_v3_dir / "stationary_fp_audit_v3.csv", index=False)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "promotion_passed": bool(lock["promotion_passed"]),
        "models_evaluated": [s[0] for s in eval_specs],
        "combined_summary_csv": str(combined_csv),
    }
    (tsum_root / "eval/val_freeze_v3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def _run_post_v3(
    cfg: dict[str, Any],
    tsum_root: Path,
    paths: dict[str, Path | None],
    results_dir: Path,
) -> None:
    lock = validate_dev_selection_lock_v3(json.loads((tsum_root / "eval/dev_selection_lock_v3.json").read_text(encoding="utf-8")))
    if not lock["promotion_passed"]:
        print("[post_v3] promotion_passed=False on train-dev; keeping v2 webapp bundle and cases_v2 intact.")
        return

    val_shard_name = str(cfg.get("split", {}).get("val_split", "val"))
    assert paths["cache_root"] is not None and paths["val_labels"] is not None
    val_shard = paths["cache_root"] / val_shard_name
    val_labels = paths["val_labels"]
    val_hardneg = paths["val_hardneg"]
    excl_dir = paths["val_exclude_dir"]

    m1_csv = _find_val_alarm_csv(tsum_root, "alarm_m1.csv")
    m3_csv = _find_val_alarm_csv(tsum_root, "alarm_m3_s0.csv")
    if m1_csv is None or m3_csv is None:
        raise FileNotFoundError("Missing alarm_m1.csv or alarm_m3_s0.csv")
    m1_df = pd.read_csv(m1_csv, dtype={"seq_id": str, "track_id": str})
    m3_df = pd.read_csv(m3_csv, dtype={"seq_id": str, "track_id": str})
    base_keys = m1_df[list(KEY_COLS)].copy()
    base_keys["seq_id"] = _normalize_series(base_keys["seq_id"]).astype(str)
    base_keys["track_id"] = _normalize_series(base_keys["track_id"]).astype(str)
    base_keys["timestep"] = pd.to_numeric(base_keys["timestep"], errors="raise").astype(np.int64)

    v2_lock = json.loads((tsum_root / "eval/dev_selection_lock_v2.json").read_text(encoding="utf-8"))
    m5_th = v2_lock["models"]["m5_v2"]["thresholds"]
    m5_cal = v2_lock["models"]["m5_v2"]["platt_calibrator"]
    m6_th = lock["models"]["m6_v3"]["thresholds"]
    m6_cal = lock["models"]["m6_v3"]["platt_calibrator"]

    m5_prob = _prob_to_full_val_df(base_keys, pd.read_parquet(tsum_root / "runs/m5_v2/pred_val.parquet"))
    m6_prob = _prob_to_full_val_df(base_keys, pd.read_parquet(tsum_root / "runs/m6_v3/pred_val.parquet"))
    m5_alarm = (m5_prob["prob"].to_numpy() >= float(m5_th["op_high_recall"])).astype(np.int8)
    m6_alarm = (m6_prob["prob"].to_numpy() >= float(m6_th["op_high_recall"])).astype(np.int8)

    post_v3_dir = tsum_root / "eval/post_analysis_v3"
    post_v3_dir.mkdir(parents=True, exist_ok=True)
    m6_alarm_csv = post_v3_dir / "val_m6_v3_alarm.csv"
    m6_prob_pq = post_v3_dir / "val_m6_v3_prob.parquet"
    m6_prob[list(KEY_COLS)].assign(alarm=m6_alarm).to_csv(m6_alarm_csv, index=False)
    m6_prob.to_parquet(m6_prob_pq, index=False)

    early_csv = _nfc_file(excl_dir, "t_cross_44미만.csv") if excl_dir else None
    frag_csv = _nfc_file(excl_dir, "track_fragment_라벨분.csv") if excl_dir else None
    main_excl = [p for p in (early_csv, frag_csv) if p is not None]

    tax_path, cases_path = classify_error_and_success_cases(
        val_shard, val_labels, val_hardneg, m3_csv, m6_alarm_csv, m6_prob_pq,
        post_v3_dir / "tables", exclude_csvs=main_excl, t_cross_min=T_CROSS_MAIN_MIN, exclude_fragments=True,
    )
    model_preds = {
        "M1": m1_df,
        "M3": m3_df,
        "M5": m5_prob.assign(alarm=m5_alarm),
        "M6": m6_prob.assign(alarm=m6_alarm),
    }
    raw_thresholds = {
        "M5": {"high_recall": float(m5_th["op_high_recall"]), "balanced": float(m5_th["op_balanced"])},
        "M6": {"high_recall": float(m6_th["op_high_recall"]), "balanced": float(m6_th["op_balanced"])},
    }
    case_pngs = plot_error_cases(
        cases_path, val_shard, model_preds, post_v3_dir / "figures/cases_v3",
        max_per_category=3, thresholds=raw_thresholds,
    )
    bundle_out = tsum_root / "webapp_bundle/webapp_bundle_v3.json"
    export_webapp_bundle(
        val_shard, val_labels, val_hardneg, model_preds, bundle_out, require_preds=True,
        model_info={
            "M1": {"label": "M1 (Rule Baseline)"},
            "M3": {"label": "M3 (PBL E2 + Rule)"},
            "M5": {"label": "M5-v2 (Past-Only v2 LGBM)", "threshold": raw_thresholds["M5"]["high_recall"], "thresholds": raw_thresholds["M5"]},
            "M6": {"label": "M6-v3 (M6-A-v2 + LGBM + HGB Stack)", "threshold": raw_thresholds["M6"]["high_recall"], "thresholds": raw_thresholds["M6"]},
        },
        platt_calibrators={"M5": m5_cal, "M6": m6_cal},
    )
    b_obj = json.loads(bundle_out.read_text(encoding="utf-8"))
    b_obj["meta"]["model_version"] = "v3"
    bundle_out.write_text(json.dumps(b_obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

    (results_dir / "tables").mkdir(parents=True, exist_ok=True)
    shutil.copy2(tax_path, results_dir / "tables/error_taxonomy_v3.csv")
    shutil.copy2(cases_path, results_dir / "tables/error_cases_v3.csv")
    cases_dst = results_dir / "figures/cases_v3"
    cases_dst.mkdir(parents=True, exist_ok=True)
    for png in case_pngs:
        shutil.copy2(png, cases_dst / Path(png).name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run T-SUM Phase-2 M6-A-v2 and M6-v3 pipeline.")
    parser.add_argument("--stage", required=True, choices=[*STAGES, "all"])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/default.yaml")
    parser.add_argument("--tsum-root", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--skip-gpu-idle-check", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.expanduser().resolve().read_text(encoding="utf-8"))
    tsum_root = Path(args.tsum_root if args.tsum_root is not None else cfg["tsum_data_root"]).expanduser().resolve()
    results_dir = args.results_dir.expanduser().resolve()
    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    paths = _resolve_val_paths(cfg, tsum_root)

    selected = STAGES if args.stage == "all" else (args.stage,)
    for st in selected:
        if st == "m6a_v2":
            _run_m6a_v2(tsum_root, seeds=seeds, epochs=int(args.epochs), device=args.device, skip_gpu_idle_check=bool(args.skip_gpu_idle_check))
        elif st == "train_dev_v3":
            _run_train_dev_v3(cfg, tsum_root, paths, seeds=seeds)
        elif st == "val_freeze_v3":
            _run_val_freeze_v3(cfg, tsum_root, paths, results_dir, n_boot=int(args.n_boot))
        elif st == "post_v3":
            _run_post_v3(cfg, tsum_root, paths, results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
