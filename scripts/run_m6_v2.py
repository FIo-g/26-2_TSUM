"""CLI runner for map-free M6-v2 feature extraction, train-dev lock, single-shot mf_val freeze, and audit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any
import unicodedata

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
from tsum.features.past_features_v2 import build_past_v2_feature_table  # noqa: E402
from tsum.models.m4_rule import _build_non_frag_alarm_index  # noqa: E402
from tsum.models.m5_lgbm import _normalize_series  # noqa: E402
from tsum.models.m6_v2 import audit_stationary_fp, tune_and_lock_v2_on_dev  # noqa: E402
from tsum.schema import (  # noqa: E402
    E2_FEATURE_COLS,
    KEY_COLS,
    OBS_STEPS,
    PAST_V2_EXTRA_COLS,
    PAST_V2_FEATURE_COLS,
    T_CROSS_MAIN_MIN,
    validate_dev_selection_lock_v2,
)
from tsum.webapp_export import export_webapp_bundle  # noqa: E402

STAGES: tuple[str, ...] = ("extract_v2", "train_dev_v2", "val_freeze_v2", "post_v2")


def _nfc_file(parent: Path, name: str) -> Path | None:
    for norm in ("NFC", "NFD"):
        cand = parent / unicodedata.normalize(norm, name)
        if cand.is_file():
            return cand
    return None


def _resolve_val_paths(cfg: dict[str, Any], tsum_root: Path) -> dict[str, Path | None]:
    pbl = cfg["pbl"]
    data_root = Path(pbl["data_root"]).expanduser().resolve()
    sehyun_dir = Path(pbl["sehyun_dir"]).expanduser().resolve()
    cache_root = (
        Path(pbl["cache_dir"]).expanduser().resolve()
        if "cache_dir" in pbl
        else data_root / "cache" / "mf-a45ff522"
    )
    score_dir = sehyun_dir.parent
    val_labels = sehyun_dir / "labels_v0.3.1.csv"
    if not val_labels.is_file():
        val_labels = score_dir / "sehyun_1130" / "labels_v0.3.1.csv"
    val_hardneg = _nfc_file(sehyun_dir, "어려운음성목록.csv")
    excl_dir = _nfc_file(sehyun_dir, "채점제외목록")
    if excl_dir is None:
        for norm in ("NFC", "NFD"):
            d = sehyun_dir / unicodedata.normalize(norm, "채점제외목록")
            if d.is_dir():
                excl_dir = d
                break
    return {
        "data_root": data_root,
        "sehyun_dir": sehyun_dir,
        "cache_root": cache_root,
        "val_labels": val_labels,
        "val_hardneg": val_hardneg,
        "val_exclude_dir": excl_dir,
    }


def _shard_alarm_index(shard_dir: Path, alarm_val_dir: Path | None) -> np.ndarray:
    rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(shard_dir / "agent_meta.npy", mmap_mode="r")
    if alarm_val_dir is not None and (alarm_val_dir / "index.npy").is_file():
        raw = np.load(alarm_val_dir / "index.npy", mmap_mode="r")
        r = np.asarray(raw[:, 0], dtype=np.int64)
        t0 = np.asarray(raw[:, 1], dtype=np.int64)
        s = np.asarray(raw[:, 2], dtype=np.int64)
        keep = np.flatnonzero(agent_meta[r, s, 1] != 0)
        r, t0, s = r[keep], t0[keep], s[keep]
    else:
        r, t0, s = _build_non_frag_alarm_index(rel_xy, valid, agent_meta)
    return np.column_stack([r, t0 + (OBS_STEPS - 1), s]).astype(np.int64)


def _merge_v2_with_v1_merged(
    v1_merged_pq: Path,
    past_v2_pq: Path,
    m6a_pq: Path | None,
    out_pq: Path,
) -> Path:
    v1_df = pd.read_parquet(v1_merged_pq)
    p2_df = pd.read_parquet(past_v2_pq)

    for df in (v1_df, p2_df):
        df["seq_id"] = _normalize_series(df["seq_id"]).astype("string")
        df["track_id"] = _normalize_series(df["track_id"]).astype("string")
        df["timestep"] = pd.to_numeric(df["timestep"], errors="raise").astype(np.int64)

    extra_cols = list(PAST_V2_EXTRA_COLS)
    # Fast positional attach when aligned; exact key merge otherwise
    if (
        len(v1_df) == len(p2_df)
        and v1_df["seq_id"].reset_index(drop=True).equals(p2_df["seq_id"].reset_index(drop=True))
        and v1_df["track_id"].reset_index(drop=True).equals(p2_df["track_id"].reset_index(drop=True))
        and v1_df["timestep"].reset_index(drop=True).equals(p2_df["timestep"].reset_index(drop=True))
    ):
        for col in extra_cols:
            v1_df[col] = p2_df[col].to_numpy(dtype=np.float32)
        merged = v1_df
    else:
        merged = v1_df.merge(
            p2_df[[*KEY_COLS, *extra_cols]],
            on=list(KEY_COLS),
            how="inner",
            validate="one_to_one",
            sort=False,
        )

    if "m6a_prob" not in merged.columns and m6a_pq is not None and m6a_pq.is_file():
        m6a_df = pd.read_parquet(m6a_pq)
        m6a_df["seq_id"] = _normalize_series(m6a_df["seq_id"]).astype("string")
        m6a_df["track_id"] = _normalize_series(m6a_df["track_id"]).astype("string")
        m6a_df["timestep"] = pd.to_numeric(m6a_df["timestep"], errors="raise").astype(np.int64)
        prob_col = "m6a_prob" if "m6a_prob" in m6a_df.columns else "prob"
        merged = merged.merge(
            m6a_df[[*KEY_COLS, prob_col]].rename(columns={prob_col: "m6a_prob"}),
            on=list(KEY_COLS),
            how="inner",
            validate="one_to_one",
            sort=False,
        )

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_pq, index=False)
    return out_pq


def _run_extract_v2(cfg: dict[str, Any], tsum_root: Path, paths: dict[str, Path | None], skip_existing: bool) -> None:
    cache_root = paths["cache_root"]
    assert cache_root is not None
    roi_cfg = dict(cfg.get("roi", {}))
    fit_shards = [f"train-{p}" for p in cfg.get("split", {}).get("fit_prefixes", ["0", "1", "2"])]
    dev_shards = [f"train-{p}" for p in cfg.get("split", {}).get("dev_prefixes", ["3"])]
    val_shard = str(cfg.get("split", {}).get("val_split", "val"))
    pbl = cfg["pbl"]
    alarm_val_dir = (
        Path(pbl["alarm_val_dir"]).expanduser().resolve()
        if "alarm_val_dir" in pbl
        else Path(paths["data_root"]) / "runs" / "a1-e2-alarm-val" / "alarm" / "val"
    )

    past_v1_dir = tsum_root / "features" / "past"
    past_v2_dir = tsum_root / "features" / "past_v2"
    past_v2_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = tsum_root / "features" / "merged"

    shard_outputs: dict[str, Path] = {}
    for sname in [*fit_shards, *dev_shards, val_shard]:
        out_pq = past_v2_dir / f"features_past_v2_{sname}.parquet"
        if skip_existing and out_pq.is_file():
            shard_outputs[sname] = out_pq
            continue
        idx = _shard_alarm_index(cache_root / sname, alarm_val_dir if sname == val_shard else None)
        v1_pq = past_v1_dir / f"features_past_{sname}.parquet"
        build_past_v2_feature_table(
            cache_root / sname,
            idx,
            out_pq,
            existing_v1_parquet=v1_pq if v1_pq.is_file() else None,
            roi_cfg=roi_cfg,
        )
        shard_outputs[sname] = out_pq

    # Concat fit/dev/val past_v2 and merge with existing v1 merged features + m6a_prob
    m6a_dir = tsum_root / "runs" / "m6a"
    fit_p2 = past_v2_dir / "past_v2_fit.parquet"
    pd.concat([pd.read_parquet(shard_outputs[s]) for s in fit_shards], ignore_index=True).to_parquet(fit_p2, index=False)
    dev_p2 = past_v2_dir / "past_v2_dev.parquet"
    pd.concat([pd.read_parquet(shard_outputs[s]) for s in dev_shards], ignore_index=True).to_parquet(dev_p2, index=False)
    val_p2 = shard_outputs[val_shard]

    _merge_v2_with_v1_merged(
        merged_dir / "fit_features.parquet", fit_p2, m6a_dir / "m6a_oof_fit.parquet", merged_dir / "fit_features_v2.parquet"
    )
    _merge_v2_with_v1_merged(
        merged_dir / "dev_features.parquet", dev_p2, m6a_dir / "m6a_pred_dev.parquet", merged_dir / "dev_features_v2.parquet"
    )
    _merge_v2_with_v1_merged(
        merged_dir / "val_features.parquet", val_p2, m6a_dir / "m6a_pred_val.parquet", merged_dir / "val_features_v2.parquet"
    )


def _run_train_dev_v2(
    cfg: dict[str, Any],
    tsum_root: Path,
    paths: dict[str, Path | None],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    v1_lock_path = tsum_root / "eval" / "dev_selection_lock.json"
    if not v1_lock_path.is_file():
        raise FileNotFoundError(f"Missing v1 dev_selection_lock.json required for baseline reference: {v1_lock_path}")
    v1_lock = json.loads(v1_lock_path.read_text(encoding="utf-8"))
    dev_m3_recall = float(v1_lock["dev_m3_recall"])
    selected_v1 = str(v1_lock["selected_m6"])
    v1_m6_dev_pr_auc = float(v1_lock["pr_auc_env"][selected_v1])

    merged_dir = tsum_root / "features" / "merged"
    fit_df = pd.read_parquet(merged_dir / "fit_features_v2.parquet")
    dev_df = pd.read_parquet(merged_dir / "dev_features_v2.parquet")
    val_df = pd.read_parquet(merged_dir / "val_features_v2.parquet")

    split_dir = tsum_root / "labels" / "splits"
    labels_fit = split_dir / "labels_fit.csv"
    hardneg_fit = split_dir / "hardneg_fit.csv"
    labels_dev = split_dir / "labels_dev.csv"
    hardneg_dev = split_dir / "hardneg_dev.csv"
    dev_excl = [split_dir / "dev_exclude_frag.csv"] if (split_dir / "dev_exclude_frag.csv").is_file() else []

    dev_shard_name = f"train-{cfg.get('split', {}).get('dev_prefixes', ['3'])[0]}"
    assert paths["cache_root"] is not None and paths["sehyun_dir"] is not None
    return tune_and_lock_v2_on_dev(
        fit_df=fit_df,
        dev_df=dev_df,
        val_df=val_df,
        labels_fit_csv=labels_fit,
        hardneg_fit_csv=hardneg_fit if hardneg_fit.is_file() else None,
        labels_dev_csv=labels_dev,
        exclude_dev_csvs=dev_excl,
        hardneg_dev_csv=hardneg_dev if hardneg_dev.is_file() else None,
        dev_shard_path=paths["cache_root"] / dev_shard_name,
        sehyun_dir=paths["sehyun_dir"],
        dev_m3_recall=dev_m3_recall,
        v1_m6_dev_pr_auc=v1_m6_dev_pr_auc,
        runs_root=tsum_root / "runs",
        out_lock_json=tsum_root / "eval" / "dev_selection_lock_v2.json",
        seeds=seeds,
    )


def _prob_to_full_val_df(
    base_keys: pd.DataFrame,
    prob_df: pd.DataFrame,
) -> pd.DataFrame:
    """Zero-pad ROI probabilities onto full `alarm_val` universe identically to v1 `val_freeze`."""
    p = prob_df[[*KEY_COLS, "prob"]].copy()
    p["seq_id"] = _normalize_series(p["seq_id"]).astype(str)
    p["track_id"] = _normalize_series(p["track_id"]).astype(str)
    p["timestep"] = pd.to_numeric(p["timestep"], errors="raise").astype(np.int64)
    merged = base_keys.merge(p, on=list(KEY_COLS), how="left", validate="one_to_one", sort=False)
    merged["prob"] = merged["prob"].fillna(0.0).astype(np.float64)
    return merged


def _find_val_alarm_csv(tsum_root: Path, filename: str) -> Path | None:
    for sub in ("eval/val/m4", "eval/val"):
        cand = tsum_root / sub / filename
        if cand.is_file():
            return cand
    return None


def _load_full_val_keys(tsum_root: Path) -> pd.DataFrame:
    for cand in ("alarm_m1.csv", "alarm_m3_s0.csv"):
        p = _find_val_alarm_csv(tsum_root, cand)
        if p is not None:
            df = pd.read_csv(p, usecols=list(KEY_COLS), dtype={"seq_id": str, "track_id": str})
            df["seq_id"] = _normalize_series(df["seq_id"]).astype(str)
            df["track_id"] = _normalize_series(df["track_id"]).astype(str)
            df["timestep"] = pd.to_numeric(df["timestep"], errors="raise").astype(np.int64)
            return df
    df = pd.read_parquet(tsum_root / "features" / "merged" / "val_features_v2.parquet", columns=list(KEY_COLS))
    df["seq_id"] = _normalize_series(df["seq_id"]).astype(str)
    df["track_id"] = _normalize_series(df["track_id"]).astype(str)
    df["timestep"] = pd.to_numeric(df["timestep"], errors="raise").astype(np.int64)
    return df


def _run_val_freeze_v2(
    cfg: dict[str, Any],
    tsum_root: Path,
    paths: dict[str, Path | None],
    results_dir: Path,
    n_boot: int,
) -> dict[str, Any]:
    lock_path = tsum_root / "eval" / "dev_selection_lock_v2.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"Missing required dev_selection_lock_v2.json: {lock_path}")
    lock = validate_dev_selection_lock_v2(json.loads(lock_path.read_text(encoding="utf-8")))

    val_shard_name = str(cfg.get("split", {}).get("val_split", "val"))
    assert paths["cache_root"] is not None and paths["sehyun_dir"] is not None and paths["val_labels"] is not None
    val_shard = paths["cache_root"] / val_shard_name
    val_labels = paths["val_labels"]
    val_hardneg = paths["val_hardneg"]
    excl_dir = paths["val_exclude_dir"]
    sehyun_dir = paths["sehyun_dir"]

    base_keys = _load_full_val_keys(tsum_root)
    eval_v2_dir = tsum_root / "eval" / "val_v2"
    eval_v2_dir.mkdir(parents=True, exist_ok=True)

    full_probs: dict[str, pd.DataFrame] = {}
    for m_key in ("m5_v2", "m6b_v2", "m6b_v2_no_oof"):
        if m_key not in lock["models"]:
            continue
        p_raw = pd.read_parquet(tsum_root / "runs" / m_key / "pred_val.parquet")
        full_probs[m_key] = _prob_to_full_val_df(base_keys, p_raw)

    v2_rows: list[dict[str, Any]] = []
    eval_specs: list[tuple[str, str, str, bool]] = [
        ("M5-v2 @ Op-HighRecall", "m5_v2", "op_high_recall", True),
        ("M5-v2 @ Op-Balanced", "m5_v2", "op_balanced", False),
        ("M6-v2 (m6b_v2) @ Op-HighRecall", "m6b_v2", "op_high_recall", True),
        ("M6-v2 (m6b_v2) @ Op-Balanced", "m6b_v2", "op_balanced", False),
    ]
    if "m6b_v2_no_oof" in full_probs:
        eval_specs.append(("M6-B-v2 (no OOF)", "m6b_v2_no_oof", "op_high_recall", True))

    alarm_tables_for_audit: dict[str, pd.DataFrame] = {}
    for display_name, m_key, op_key, include_prob in eval_specs:
        th = float(lock["models"][m_key]["thresholds"][op_key])
        p_df = full_probs[m_key]
        a_df = p_df[list(KEY_COLS)].assign(alarm=(p_df["prob"].to_numpy() >= th).astype(np.int8))
        rows = evaluate_model_subsets(
            display_name,
            a_df,
            p_df if include_prob else None,
            val_shard,
            val_labels,
            excl_dir,
            val_hardneg,
            sehyun_dir,
            with_ci=True,
            n_boot=n_boot,
            seed=42,
        )
        v2_rows.extend(rows)
        if display_name in ("M5-v2 @ Op-HighRecall", "M6-v2 (m6b_v2) @ Op-HighRecall", "M6-v2 (m6b_v2) @ Op-Balanced"):
            alarm_tables_for_audit[display_name] = a_df

    # Merge with preserved v1 val_eval_summary.csv if present (never overwrite v1 file!)
    v1_summary_csv = tsum_root / "eval" / "val" / "val_eval_summary.csv"
    v2_df = pd.DataFrame(v2_rows)
    if v1_summary_csv.is_file():
        v1_df = pd.read_csv(v1_summary_csv)
        v1_clean = v1_df[~v1_df["model"].isin(set(v2_df["model"]))].copy()
        combined_df = pd.concat([v1_clean, v2_df], ignore_index=True)
    else:
        combined_df = v2_df

    combined_csv = eval_v2_dir / "val_eval_summary_v2.csv"
    combined_df.to_csv(combined_csv, index=False)

    # Build PR curves for v1 + v2 probability models on main subset
    early_csv = _nfc_file(excl_dir, "t_cross_44미만.csv") if excl_dir else None
    frag_csv = _nfc_file(excl_dir, "track_fragment_라벨분.csv") if excl_dir else None
    main_excl = [p for p in (early_csv, frag_csv) if p is not None]

    curves_dict: dict[str, pd.DataFrame] = {}
    v1_m5_pq = next(
        (p for p in (tsum_root / "runs/m5/pred_val_mean.parquet", tsum_root / "runs/m5/pred_val.parquet") if p.is_file()),
        None,
    )
    v1_m6_pq = next(
        (p for p in (tsum_root / "runs/m6b/pred_val_mean.parquet", tsum_root / "runs/m6b/pred_val.parquet") if p.is_file()),
        None,
    )
    if v1_m5_pq is not None:
        curves_dict["M5 (v1)"], _, _ = compute_episode_pr_curve(
            val_labels, _prob_to_full_val_df(base_keys, pd.read_parquet(v1_m5_pq)), main_excl, val_hardneg, sehyun_dir
        )
    if v1_m6_pq is not None:
        curves_dict["M6 (v1)"], _, _ = compute_episode_pr_curve(
            val_labels, _prob_to_full_val_df(base_keys, pd.read_parquet(v1_m6_pq)), main_excl, val_hardneg, sehyun_dir
        )
    for label, m_key in (("M5-v2", "m5_v2"), ("M6-v2", "m6b_v2")):
        if m_key in full_probs:
            curves_dict[label], _, _ = compute_episode_pr_curve(
                val_labels, full_probs[m_key], main_excl, val_hardneg, sehyun_dir
            )

    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    generate_final_tables_and_figures(combined_csv, curves_dict, tables_dir, figures_dir)

    # Stationary-vehicle FP audit (M1, M2, M3, M6 v1, M5-v2, M6-v2)
    audit_alarms: dict[str, pd.DataFrame] = {}
    for label, fname in (("M1", "alarm_m1.csv"), ("M2 (CV)", "alarm_m2_cv.csv"), ("M3 (s0)", "alarm_m3_s0.csv")):
        p = _find_val_alarm_csv(tsum_root, fname)
        if p is not None:
            audit_alarms[label] = pd.read_csv(p, dtype={"seq_id": str, "track_id": str})
    v1_lock_path = tsum_root / "eval" / "dev_selection_lock.json"
    if v1_m6_pq is not None and v1_lock_path.is_file():
        v1_lock = json.loads(v1_lock_path.read_text(encoding="utf-8"))
        sel_v1 = v1_lock["selected_m6"]
        th_v1 = float(v1_lock["thresholds"][sel_v1]["op_high_recall"])
        p_v1 = _prob_to_full_val_df(base_keys, pd.read_parquet(v1_m6_pq))
        audit_alarms["M6 (v1) @ Op-HighRecall"] = p_v1[list(KEY_COLS)].assign(
            alarm=(p_v1["prob"].to_numpy() >= th_v1).astype(np.int8)
        )
    audit_alarms.update(alarm_tables_for_audit)

    val_v2_feat = pd.read_parquet(
        tsum_root / "features" / "merged" / "val_features_v2.parquet",
        columns=[*KEY_COLS, "v_abs_10"],
    )
    audit_df = audit_stationary_fp(audit_alarms, val_v2_feat, val_labels, main_excl, sehyun_dir)
    _write_table_pair(audit_df, tables_dir / "stationary_fp_audit", "Stationary-Vehicle (v_abs < 0.5 m/s) False Alarm Audit")
    audit_df.to_csv(eval_v2_dir / "stationary_fp_audit.csv", index=False)

    summary_payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "promotion_passed": bool(lock["promotion_passed"]),
        "models_evaluated": [s[0] for s in eval_specs],
        "combined_summary_csv": str(combined_csv),
        "stationary_audit_csv": str(tables_dir / "stationary_fp_audit.csv"),
    }
    (tsum_root / "eval" / "val_freeze_v2_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary_payload


def _run_post_v2(
    cfg: dict[str, Any],
    tsum_root: Path,
    paths: dict[str, Path | None],
    results_dir: Path,
) -> None:
    lock_path = tsum_root / "eval" / "dev_selection_lock_v2.json"
    lock = validate_dev_selection_lock_v2(json.loads(lock_path.read_text(encoding="utf-8")))
    if not lock["promotion_passed"]:
        print("[post_v2] promotion_passed=False on train-dev; keeping v1 webapp bundle and error cases intact.")
        return

    val_shard_name = str(cfg.get("split", {}).get("val_split", "val"))
    assert paths["cache_root"] is not None and paths["sehyun_dir"] is not None and paths["val_labels"] is not None
    val_shard = paths["cache_root"] / val_shard_name
    val_labels = paths["val_labels"]
    val_hardneg = paths["val_hardneg"]
    excl_dir = paths["val_exclude_dir"]
    sehyun_dir = paths["sehyun_dir"]

    m1_csv = _find_val_alarm_csv(tsum_root, "alarm_m1.csv")
    m3_csv = _find_val_alarm_csv(tsum_root, "alarm_m3_s0.csv")
    if m1_csv is None or m3_csv is None:
        raise FileNotFoundError(f"Missing alarm_m1.csv or alarm_m3_s0.csv under {tsum_root / 'eval/val'}")
    m1_df = pd.read_csv(m1_csv, dtype={"seq_id": str, "track_id": str})
    m3_df = pd.read_csv(m3_csv, dtype={"seq_id": str, "track_id": str})
    base_keys = m1_df[list(KEY_COLS)].copy()
    base_keys["seq_id"] = _normalize_series(base_keys["seq_id"]).astype(str)
    base_keys["track_id"] = _normalize_series(base_keys["track_id"]).astype(str)
    base_keys["timestep"] = pd.to_numeric(base_keys["timestep"], errors="raise").astype(np.int64)

    m5_v2_prob = _prob_to_full_val_df(base_keys, pd.read_parquet(tsum_root / "runs" / "m5_v2" / "pred_val.parquet"))
    m6_v2_prob = _prob_to_full_val_df(base_keys, pd.read_parquet(tsum_root / "runs" / "m6b_v2" / "pred_val.parquet"))

    m5_th = lock["models"]["m5_v2"]["thresholds"]
    m6_th = lock["models"]["m6b_v2"]["thresholds"]
    m5_cal = lock["models"]["m5_v2"]["platt_calibrator"]
    m6_cal = lock["models"]["m6b_v2"]["platt_calibrator"]

    post_v2_dir = tsum_root / "eval" / "post_analysis_v2"
    post_v2_dir.mkdir(parents=True, exist_ok=True)
    early_csv = _nfc_file(excl_dir, "t_cross_44미만.csv") if excl_dir else None
    frag_csv = _nfc_file(excl_dir, "track_fragment_라벨분.csv") if excl_dir else None
    main_excl = [p for p in (early_csv, frag_csv) if p is not None]

    m6_alarm_df = m6_v2_prob[list(KEY_COLS)].assign(
        alarm=(m6_v2_prob["prob"].to_numpy() >= float(m6_th["op_high_recall"])).astype(np.int8),
    )
    m5_alarm_df = m5_v2_prob[list(KEY_COLS)].assign(
        alarm=(m5_v2_prob["prob"].to_numpy() >= float(m5_th["op_high_recall"])).astype(np.int8),
    )
    m6_alarm_csv = post_v2_dir / "val_m6_v2_alarm.csv"
    m6_prob_pq = post_v2_dir / "val_m6_v2_prob.parquet"
    m6_alarm_df.to_csv(m6_alarm_csv, index=False)
    m6_v2_prob.to_parquet(m6_prob_pq, index=False)

    tax_path, cases_path = classify_error_and_success_cases(
        val_shard,
        val_labels,
        val_hardneg,
        m3_csv,
        m6_alarm_csv,
        m6_prob_pq,
        post_v2_dir / "tables",
        exclude_csvs=main_excl,
        t_cross_min=T_CROSS_MAIN_MIN,
        exclude_fragments=True,
    )
    model_preds = {
        "M1": m1_df,
        "M3": m3_df,
        "M5": m5_v2_prob.assign(alarm=m5_alarm_df["alarm"].to_numpy()),
        "M6": m6_v2_prob.assign(alarm=m6_alarm_df["alarm"].to_numpy()),
    }
    raw_thresholds = {
        "M5": {"high_recall": float(m5_th["op_high_recall"]), "balanced": float(m5_th["op_balanced"])},
        "M6": {"high_recall": float(m6_th["op_high_recall"]), "balanced": float(m6_th["op_balanced"])},
    }
    case_pngs = plot_error_cases(
        cases_path,
        val_shard,
        model_preds,
        post_v2_dir / "figures" / "cases_v2",
        max_per_category=3,
        thresholds=raw_thresholds,
    )

    bundle_out = tsum_root / "webapp_bundle" / "webapp_bundle_v2.json"
    export_webapp_bundle(
        val_shard,
        val_labels,
        val_hardneg,
        model_preds,
        bundle_out,
        require_preds=True,
        model_info={
            "M1": {"label": "M1 (Rule Baseline)"},
            "M3": {"label": "M3 (PBL E2 + Rule)"},
            "M5": {
                "label": "M5-v2 (Past-Only v2 LGBM)",
                "threshold": raw_thresholds["M5"]["high_recall"],
                "thresholds": raw_thresholds["M5"],
            },
            "M6": {
                "label": "M6-v2 (E2 + NeighborFlow + v_abs)",
                "threshold": raw_thresholds["M6"]["high_recall"],
                "thresholds": raw_thresholds["M6"],
            },
        },
        platt_calibrators={"M5": m5_cal, "M6": m6_cal},
    )
    # Tag model_version = "v2" cleanly inside bundle meta
    b_obj = json.loads(bundle_out.read_text(encoding="utf-8"))
    b_obj["meta"]["model_version"] = "v2"
    bundle_out.write_text(json.dumps(b_obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

    # Sync additive _v2 tables and cases_v2/ without overwriting v1 files
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)
    shutil.copy2(tax_path, results_dir / "tables" / "error_taxonomy_v2.csv")
    shutil.copy2(cases_path, results_dir / "tables" / "error_cases_v2.csv")
    cases_dst = results_dir / "figures" / "cases_v2"
    cases_dst.mkdir(parents=True, exist_ok=True)
    for png in case_pngs:
        shutil.copy2(png, cases_dst / Path(png).name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run T-SUM M6-v2 pipeline stages.")
    parser.add_argument("--stage", required=True, choices=[*STAGES, "all"])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--tsum-root", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--skip-extract-if-exists", action="store_true")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.expanduser().resolve().read_text(encoding="utf-8"))
    tsum_root = Path(args.tsum_root if args.tsum_root is not None else cfg["tsum_data_root"]).expanduser().resolve()
    results_dir = args.results_dir.expanduser().resolve()
    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    paths = _resolve_val_paths(cfg, tsum_root)

    selected = STAGES if args.stage == "all" else (args.stage,)
    for st in selected:
        if st == "extract_v2":
            _run_extract_v2(cfg, tsum_root, paths, skip_existing=bool(args.skip_extract_if_exists))
        elif st == "train_dev_v2":
            _run_train_dev_v2(cfg, tsum_root, paths, seeds=seeds)
        elif st == "val_freeze_v2":
            _run_val_freeze_v2(cfg, tsum_root, paths, results_dir, n_boot=int(args.n_boot))
        elif st == "post_v2":
            _run_post_v2(cfg, tsum_root, paths, results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
