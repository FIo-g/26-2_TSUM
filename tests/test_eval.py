"""Tests for M5/M6-B models, metrics adapter, fast PR sweep, Platt calibration, CI, and subset evaluation (Track 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tsum.eval.metrics_adapter import score_alarm_table
from tsum.eval.operating_point import (
    NO_PREC_COLS,
    apply_platt,
    evaluate_model_subsets,
    fit_platt_calibrator,
    generate_final_tables_and_figures,
    scenario_bootstrap_ci,
    select_m6_and_lock_thresholds,
)
from tsum.eval.pr_curve import build_threshold_grid, compute_episode_pr_curve, monotone_pr_auc
from tsum.models.m5_lgbm import sample_train_fit_rows, train_and_predict_m5
from tsum.models.m6_stack import train_and_predict_m6b
from tsum.schema import (
    AV2_ATTRIBUTION,
    E2_FEATURE_COLS,
    EXCLUDE_COLS,
    HARDNEG_COLS,
    LABEL_COLS,
    PAST_FEATURE_COLS,
    make_mock_workspace,
    validate_dev_selection_lock,
)


def _make_feature_split(prefix: str, n_seqs: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [
        {
            "seq_id": f"{prefix}_{s}",
            "track_id": "veh_1",
            "timestep": t,
            **{c: float(rng.normal()) for c in (*PAST_FEATURE_COLS, *E2_FEATURE_COLS)},
            "m6a_prob": float(rng.uniform()),
        }
        for s in range(n_seqs)
        for t in range(19, 80)
    ]
    return pd.DataFrame(rows)


def test_m5_m6b_feature_isolation_disjoint_splits_and_post_crossing_y0(tmp_path):
    fit_df = _make_feature_split("fit", 4, seed=7)
    dev_df = _make_feature_split("dev", 2, seed=8)
    val_df = _make_feature_split("val", 2, seed=9)

    lbl_csv, hn_csv = tmp_path / "fit_labels.csv", tmp_path / "fit_hn.csv"
    pd.DataFrame(
        [
            ("fit_0", "veh_1", "cut_in", 30, 55, 55, "left", "v0.3.1"),
            ("fit_2", "veh_1", "cut_in_ambiguous", 20, 45, 45, "left", "v0.3.1"),
        ],
        columns=LABEL_COLS,
    ).to_csv(lbl_csv, index=False)
    pd.DataFrame([("fit_1", "veh_1", 50, "lane_encroachment", 12.0)], columns=HARDNEG_COLS).to_csv(
        hn_csv, index=False
    )

    sampled = sample_train_fit_rows(fit_df, lbl_csv, hn_csv, neg_ratio=2, seed=0)
    assert not (sampled["seq_id"] == "fit_2").any()  # cut_in_ambiguous vehicle excluded entirely
    assert (sampled.loc[(sampled["seq_id"] == "fit_0") & (sampled["timestep"] > 55), "y"] == 0).all()
    assert (sampled.loc[(sampled["seq_id"] == "fit_0") & sampled["timestep"].between(30, 55), "y"] == 1).all()
    assert len(sampled.loc[(sampled["seq_id"] == "fit_1") & sampled["timestep"].between(25, 50)]) == 26

    # M5 strictly uses PAST_FEATURE_COLS only (mutating E2/m6a_prob must not change predictions)
    m5_out = train_and_predict_m5(fit_df, lbl_csv, hn_csv, dev_df, val_df, tmp_path / "m5", neg_ratio=2)
    m5_dev = pd.read_parquet(m5_out["pred_dev"])
    assert m5_dev["prob"].between(0.0, 1.0).all()

    dev_mutated = dev_df.copy()
    for col in (*E2_FEATURE_COLS, "m6a_prob"):
        dev_mutated[col] = 999.0
    m5_mut = train_and_predict_m5(
        fit_df.drop(columns=[*E2_FEATURE_COLS, "m6a_prob"]),
        lbl_csv,
        hn_csv,
        dev_mutated,
        None,
        tmp_path / "m5_none",
        neg_ratio=2,
    )
    assert "pred_val" not in m5_mut
    pd.testing.assert_frame_equal(m5_dev, pd.read_parquet(m5_mut["pred_dev"]))

    with pytest.raises(ValueError, match="m6a_prob"):
        train_and_predict_m6b(fit_df, lbl_csv, hn_csv, dev_df.drop(columns=["m6a_prob"]), val_df, tmp_path / "m6b_err")
    with pytest.raises(ValueError, match="disjoint|leak"):
        train_and_predict_m6b(fit_df, lbl_csv, hn_csv, fit_df.iloc[:10], val_df, tmp_path / "m6b_leak")

    m6_out = train_and_predict_m6b(fit_df, lbl_csv, hn_csv, dev_df, val_df, tmp_path / "m6b", neg_ratio=2)
    assert pd.read_parquet(m6_out["pred_val"])["prob"].between(0.0, 1.0).all()
    m6_no_oof = train_and_predict_m6b(
        fit_df.drop(columns=["m6a_prob"]),
        lbl_csv,
        hn_csv,
        dev_df.drop(columns=["m6a_prob"]),
        None,
        tmp_path / "m6b_no_oof",
        include_m6a_oof=False,
        neg_ratio=2,
    )
    assert "pred_val" not in m6_no_oof and m6_no_oof["model"].is_file()


def test_fast_pr_sweep_matches_sehyun_metrics_exactly(tmp_path):
    # Review Focus #3: vectorized sweep in pr_curve.py MUST match sehyun_1130/metrics.py::evaluate()
    # across all thresholds (including n_ep==0, non-consecutive gaps, hard_neg_fp tie-break, excluded tracks).
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    lbl_df = pd.read_csv(ws["val_labels_csv"])
    lbl_ext = pd.concat(
        [
            lbl_df,
            pd.DataFrame(
                [
                    ("val_0002", "ambig_veh", "cut_in_ambiguous", 30, 55, 55, "left", "v0.3.1"),
                    ("val_0002", "excl_veh", "cut_in", 30, 55, 55, "left", "v0.3.1"),
                ],
                columns=LABEL_COLS,
            ),
        ],
        ignore_index=True,
    )
    lbl_csv = tmp_path / "labels_ext.csv"
    lbl_ext.to_csv(lbl_csv, index=False)

    excl_csv = tmp_path / "excl.csv"
    pd.DataFrame([("val_0002", "excl_veh", "manual")], columns=EXCLUDE_COLS).to_csv(excl_csv, index=False)

    hn_df = pd.read_csv(ws["val_hardneg_csv"])
    hn_ext = pd.concat(
        [
            hn_df,
            pd.DataFrame([(ws["hardneg_seq_id"], "hn_veh", 55, "aaa_first_reason", 15.0)], columns=HARDNEG_COLS),
        ],
        ignore_index=True,
    )
    hn_csv = tmp_path / "hn_ext.csv"
    hn_ext.to_csv(hn_csv, index=False)

    prob_df = pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "prob": 0.85},
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 42, "prob": 0.90},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "prob": 0.60},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 45, "prob": 0.95},
        {"seq_id": "val_0002", "track_id": "ambig_veh", "timestep": 45, "prob": 0.98},
        {"seq_id": "val_0002", "track_id": "excl_veh", "timestep": 45, "prob": 0.98},
    ])
    curve, auc_val, r_at_fp = compute_episode_pr_curve(lbl_csv, prob_df, [excl_csv], hn_csv, ws["sehyun_dir"])
    assert np.isfinite(auc_val) and set(r_at_fp) == {1000, 1500, 2960}
    assert (curve["n_alarm_episodes"] == 0).any()

    for _, row in curve.iterrows():
        alarm_df = prob_df.assign(alarm=(prob_df["prob"] >= row["threshold"]).astype(int))[
            ["seq_id", "track_id", "timestep", "alarm"]
        ]
        ref = score_alarm_table(lbl_csv, alarm_df, [excl_csv], hn_csv, ws["sehyun_dir"])
        assert int(row["false_alarms"]) == int(ref["event"]["n_false_alarm_episodes"])
        assert int(row["n_alarm_episodes"]) == int(ref["event"]["n_alarm_episodes"])
        assert float(row["event_recall"]) == pytest.approx(float(ref["event"]["recall"] or 0.0))
        if ref["event"]["precision"] is None:
            assert np.isnan(row["event_precision"])
        else:
            assert float(row["event_precision"]) == pytest.approx(float(ref["event"]["precision"]))
        assert int(row["hard_neg_fp"]) == int(ref["hard_negatives"]["n_false_alarm_episodes_on_hard_negatives"])
        if ref["lead_time_s"]["median"] is not None:
            assert float(row["lead_median"]) == pytest.approx(float(ref["lead_time_s"]["median"]))


def test_monotone_pr_auc_and_threshold_grid():
    grid = build_threshold_grid(np.linspace(0.0, 1.0, 200))
    assert np.all(np.diff(grid) < 0)
    assert int((grid > 0.5).sum()) >= 20 and float(grid[0]) > 0.995
    # Drops NaN (n_ep==0), takes monotone upper envelope, prepends (0, p_env[0])
    auc = monotone_pr_auc(np.array([0.0, 0.5, 1.0]), np.array([np.nan, 0.4, 0.8]))
    assert auc == pytest.approx(0.8)


def test_platt_calibrator_is_strictly_monotonic_and_alarm_preserving():
    # Review Focus #2: a > 0 strictly monotonic Platt preserves every threshold decision identically
    rng = np.random.default_rng(42)
    raw = rng.uniform(1e-4, 0.999, size=5000)
    y = (rng.uniform(size=5000) < (raw ** 3)).astype(int)
    cal = fit_platt_calibrator(raw, y)
    assert cal["a"] > 0.0 and np.isfinite(cal["b"])
    for tau in (0.05, 0.25, 0.5, 0.85):
        assert np.array_equal(apply_platt(raw, cal) >= apply_platt(tau, cal), raw >= tau)


def test_select_m6_lock_schema_and_subset_export(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    prob_df = pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "prob": 0.92},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "prob": 0.15},
    ])
    lock = select_m6_and_lock_thresholds(
        {"m5": prob_df, "m6a": prob_df, "m6b": prob_df},
        dev_m3_recall=0.75,
        labels_csv=ws["val_labels_csv"],
        exclude_csvs=[],
        hardneg_csv=ws["val_hardneg_csv"],
        sehyun_dir=ws["sehyun_dir"],
        out_json=tmp_path / "lock.json",
    )
    assert validate_dev_selection_lock(lock)["target_high_recall"] == pytest.approx(0.80)
    assert "op_high_recall" in lock["thresholds"]["m6b"] and "op_balanced" in lock["thresholds"]["m6b"]

    alarm_df = prob_df.assign(alarm=(prob_df["prob"] >= lock["thresholds"]["m6b"]["op_high_recall"]).astype(int))[
        ["seq_id", "track_id", "timestep", "alarm"]
    ]
    ci = scenario_bootstrap_ci(
        ws["val_labels_csv"], alarm_df, [], ws["val_hardneg_csv"], ws["sehyun_dir"], n_boot=50, seed=42
    )
    assert set(ci) == {"event_recall", "event_precision", "false_alarms"}

    rows = evaluate_model_subsets(
        "M6",
        alarm_df,
        prob_df,
        ws["cache_val"],
        ws["val_labels_csv"],
        None,
        ws["val_hardneg_csv"],
        ws["sehyun_dir"],
        with_ci=True,
        n_boot=25,
    )
    by_sub = {r["subset"]: r for r in rows}
    assert set(by_sub) == {"main", "straight", "curve", "le20m", "tcross_25_43"}
    for sub_name in ("le20m", "tcross_25_43"):
        for col in NO_PREC_COLS:
            assert by_sub[sub_name][col] is None

    # Tie-break test: within 1e-3 PR-AUC_env, select model with fewer Op-HighRecall false alarms
    prob_fp = pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "prob": 0.92},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "prob": 0.95},
    ])
    tie_lock = select_m6_and_lock_thresholds(
        {"m5": prob_df, "m6a": prob_df, "m6b": prob_fp},
        dev_m3_recall=0.75,
        labels_csv=ws["val_labels_csv"],
        exclude_csvs=[],
        hardneg_csv=ws["val_hardneg_csv"],
        sehyun_dir=ws["sehyun_dir"],
        out_json=tmp_path / "tie_lock.json",
    )
    assert tie_lock["selected_m6"] == "m6a"

    summary_csv = tmp_path / "eval_summary.csv"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    curve_df, _, _ = compute_episode_pr_curve(
        ws["val_labels_csv"], prob_df, [], ws["val_hardneg_csv"], ws["sehyun_dir"]
    )
    out_files = generate_final_tables_and_figures(
        summary_csv, {"M6": curve_df}, tmp_path / "tables", tmp_path / "figures"
    )
    names = {p.name for p in out_files}
    assert names == {
        "model_comparison.csv",
        "model_comparison.md",
        "model_ablation.csv",
        "model_ablation.md",
        "model_straight_curve.csv",
        "model_straight_curve.md",
        "pr_curves.png",
        "fp_comparison.png",
    }
    for p in out_files:
        assert p.is_file() and p.stat().st_size > 0
        if p.suffix == ".md":
            assert AV2_ATTRIBUTION in p.read_text(encoding="utf-8")
