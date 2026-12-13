import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsum.eval.error_taxonomy import classify_error_and_success_cases
from tsum.labels.extract import extract_scenario_labels, extract_split_labels, verify_val_parity
from tsum.labels.split import build_train_fit_dev_splits, check_roi_coverage
from tsum.schema import (
    ERROR_CASE_COLS,
    ERROR_TAXONOMY_COLS,
    EXCLUDE_COLS,
    HARDNEG_COLS,
    HZ,
    LABEL_COLS,
    make_mock_workspace,
)


def test_extract_scenario_labels_uses_parquet_velocity_lat_s_raw_and_frag_tracking(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    seq_id = ws["cutin_seq_id"]
    p_path = ws["av2_val"] / seq_id / f"scenario_{seq_id}.parquet"
    m_path = ws["av2_val"] / seq_id / f"log_map_archive_{seq_id}.json"

    labels, hardnegs, frags = extract_scenario_labels(p_path, m_path, ws["sehyun_dir"])
    df_l = pd.DataFrame(labels, columns=LABEL_COLS)
    df_h = pd.DataFrame(hardnegs, columns=HARDNEG_COLS)
    assert (df_l["event_type"] == "cut_in").any()
    assert (df_h["reason"] == "crossing").any()
    assert frags == []

    # Verify parquet velocity_x/y is used directly (zeroing velocity_x/y -> stationary rejection)
    pq_df = pd.read_parquet(p_path)
    zero_vel = pq_df.copy()
    zero_vel.loc[zero_vel["track_id"] == "cutin_veh", ["velocity_x", "velocity_y"]] = 0.0
    zero_pq = tmp_path / f"scenario_{seq_id}.parquet"
    zero_vel.to_parquet(zero_pq, index=False)
    l_zero, _, _ = extract_scenario_labels(zero_pq, m_path, ws["sehyun_dir"])
    assert not any(r["track_id"] == "cutin_veh" for r in l_zero)

    # Verify fallback when velocity columns are missing
    no_vel_pq = tmp_path / "novel" / f"scenario_{seq_id}.parquet"
    no_vel_pq.parent.mkdir()
    pq_df.drop(columns=["velocity_x", "velocity_y"]).to_parquet(no_vel_pq, index=False)
    l_fb, _, _ = extract_scenario_labels(no_vel_pq, m_path, ws["sehyun_dir"])
    assert any(r["track_id"] == "cutin_veh" and r["event_type"] == "cut_in" for r in l_fb)


def test_extract_records_fragments_both_event_types_and_detects_lane_encroachment(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    seq_id = ws["cutin_seq_id"]
    p_path = ws["av2_val"] / seq_id / f"scenario_{seq_id}.parquet"
    m_path = ws["av2_val"] / seq_id / f"log_map_archive_{seq_id}.json"
    base_df = pd.read_parquet(p_path)

    # Build a synthetic scenario with:
    # 1) frag_cutin (object_category=0, cut_in)
    # 2) frag_ambig (object_category=0, cut_in_ambiguous: crosses then retreats within 1s)
    # 3) touch_veh (object_category=2, approaches to y=1.9 <= 1.75+0.35 then retreats to y=3.2)
    av = base_df[base_df["track_id"] == "AV"].sort_values("timestep").copy()
    n_steps = len(av)
    ts = av["timestep"].to_numpy()
    ego_x = av["position_x"].to_numpy()

    def make_actor(tid: str, y_vals: np.ndarray, obj_cat: int) -> pd.DataFrame:
        px = ego_x + 15.0
        vx = np.gradient(px) * HZ
        vy = np.gradient(y_vals) * HZ
        return pd.DataFrame({
            "scenario_id": seq_id,
            "track_id": tid,
            "object_type": "vehicle",
            "object_category": obj_cat,
            "timestep": ts,
            "position_x": px,
            "position_y": y_vals,
            "velocity_x": vx,
            "velocity_y": vy,
            "heading": np.arctan2(vy, vx),
        })

    cut_y = base_df[base_df["track_id"] == "cutin_veh"].sort_values("timestep")["position_y"].to_numpy()

    ambig_y = np.full(n_steps, 3.2, dtype=np.float64)
    ambig_y[30:56] = np.linspace(3.2, 1.65, 26)
    ambig_y[56:66] = np.linspace(1.65, 2.8, 10)
    ambig_y[66:] = 3.0

    touch_y = np.full(n_steps, 3.2, dtype=np.float64)
    touch_y[30:51] = np.linspace(3.2, 1.9, 21)
    touch_y[51:66] = np.linspace(1.9, 3.1, 15)

    custom_dir = tmp_path / "custom_split" / seq_id
    custom_dir.mkdir(parents=True)
    custom_pq = custom_dir / f"scenario_{seq_id}.parquet"
    custom_map = custom_dir / f"log_map_archive_{seq_id}.json"
    custom_map.write_text(m_path.read_text(encoding="utf-8"), encoding="utf-8")
    pd.concat([
        av,
        make_actor("frag_cutin", cut_y, 0),
        make_actor("frag_ambig", ambig_y, 0),
        make_actor("touch_veh", touch_y, 2),
    ], ignore_index=True).to_parquet(custom_pq, index=False)

    out = extract_split_labels(custom_dir.parent, tmp_path / "extracted", ws["sehyun_dir"], workers=1)
    assert set(out) == {"labels", "hard_negatives", "exclude_early", "exclude_20m", "exclude_frag"}

    lbl_df = pd.read_csv(out["labels"], dtype={"seq_id": str, "track_id": str})
    hn_df = pd.read_csv(out["hard_negatives"], dtype={"seq_id": str, "track_id": str})
    frag_df = pd.read_csv(out["exclude_frag"], dtype={"seq_id": str, "track_id": str})

    assert set(lbl_df["event_type"]) >= {"cut_in", "cut_in_ambiguous"}
    # Both cut_in and cut_in_ambiguous tracks with object_category == 0 must be in exclude_frag
    assert set(frag_df["track_id"]) == {"frag_cutin", "frag_ambig"}
    assert tuple(frag_df.columns) == EXCLUDE_COLS
    # touch_veh must appear as lane_encroachment, while frag_cutin must NOT
    assert set(hn_df.loc[hn_df["reason"] == "lane_encroachment", "track_id"]) == {"touch_veh"}


def test_extract_split_labels_respects_seq_ids_and_early_gt20_excludes(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    # Run across both val scenarios with workers=2 to exercise ProcessPoolExecutor path
    out_all = extract_split_labels(ws["av2_val"], tmp_path / "val_all", ws["sehyun_dir"], workers=2)
    hn_all = pd.read_csv(out_all["hard_negatives"], dtype={"seq_id": str, "track_id": str})
    assert len(hn_all) >= 2

    out = extract_split_labels(
        ws["av2_val"], tmp_path / "val_out", ws["sehyun_dir"], workers=1, seq_ids=[ws["cutin_seq_id"]],
    )
    lbl = pd.read_csv(out["labels"], dtype={"seq_id": str, "track_id": str})
    hn = pd.read_csv(out["hard_negatives"], dtype={"seq_id": str, "track_id": str})
    assert set(lbl["seq_id"]) == {ws["cutin_seq_id"]}
    assert set(hn["seq_id"]) == {ws["cutin_seq_id"]}
    for key in ("exclude_early", "exclude_20m", "exclude_frag"):
        df = pd.read_csv(out[key])
        assert tuple(df.columns) == EXCLUDE_COLS

    # Shift cutin_veh to x=25m and t_cross=35 -> should populate exclude_early and exclude_20m
    p_path = ws["av2_val"] / ws["cutin_seq_id"] / f"scenario_{ws['cutin_seq_id']}.parquet"
    m_path = ws["av2_val"] / ws["cutin_seq_id"] / f"log_map_archive_{ws['cutin_seq_id']}.json"
    pq_df = pd.read_parquet(p_path)
    av_x = pq_df[pq_df["track_id"] == "AV"].sort_values("timestep")["position_x"].to_numpy()
    cut_mask = pq_df["track_id"] == "cutin_veh"
    pq_df.loc[cut_mask, "position_x"] = av_x + 25.0
    from tsum.schema import _cutin_y
    early_y = _cutin_y(len(av_x), t_cross=35)
    pq_df.loc[cut_mask, "position_y"] = early_y
    early_dir = tmp_path / "early25" / ws["cutin_seq_id"]
    early_dir.mkdir(parents=True)
    pq_df.to_parquet(early_dir / f"scenario_{ws['cutin_seq_id']}.parquet", index=False)
    (early_dir / f"log_map_archive_{ws['cutin_seq_id']}.json").write_text(m_path.read_text(encoding="utf-8"), encoding="utf-8")
    out_early = extract_split_labels(early_dir.parent, tmp_path / "early_out", ws["sehyun_dir"], workers=1)
    assert (pd.read_csv(out_early["exclude_early"])["track_id"] == "cutin_veh").any()
    assert (pd.read_csv(out_early["exclude_20m"])["track_id"] == "cutin_veh").any()


def test_verify_val_parity_gates_labels_and_crossing_while_logging_encroachment(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    ref_hn = tmp_path / "ref_hn.csv"
    ext_hn = tmp_path / "ext_hn.csv"
    pd.DataFrame([
        (ws["cutin_seq_id"], "v1", 48, "crossing", 15.0),
        (ws["hardneg_seq_id"], "v2", 55, "lane_encroachment", 14.0),
    ], columns=HARDNEG_COLS).to_csv(ref_hn, index=False)
    pd.DataFrame([
        (ws["cutin_seq_id"], "v1", 48, "crossing", 15.0),
    ], columns=HARDNEG_COLS).to_csv(ext_hn, index=False)

    res = verify_val_parity(
        ws["val_labels_csv"],
        ws["val_labels_csv"],
        min_score=0.99,
        strict=False,
        extracted_hardneg_csv=ext_hn,
        reference_hardneg_csv=ref_hn,
    )
    assert res["passed"] is True
    assert res["crossing_recall"] == pytest.approx(1.0)
    assert res["lane_encroachment_recall"] == pytest.approx(0.0)

    # Missing crossing hard-negative must fail `passed`
    empty_hn = tmp_path / "empty_hn.csv"
    pd.DataFrame(columns=HARDNEG_COLS).to_csv(empty_hn, index=False)
    bad = verify_val_parity(
        ws["val_labels_csv"],
        ws["val_labels_csv"],
        min_score=0.99,
        strict=False,
        extracted_hardneg_csv=empty_hn,
        reference_hardneg_csv=ref_hn,
    )
    assert bad["passed"] is False


def test_event_level_roi_gate_allows_early_overtaking_frames_but_fails_on_uncovered_event(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    out = build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "splits")
    assert set(out) == {"fit_seqs", "dev_seqs", "dev_exclude_early", "roi_coverage_report"}
    fit_ids = set(out["fit_seqs"].read_text(encoding="utf-8").splitlines())
    dev_ids = set(out["dev_seqs"].read_text(encoding="utf-8").splitlines())
    assert fit_ids.isdisjoint(dev_ids)
    dev_early = pd.read_csv(out["dev_exclude_early"])
    assert len(dev_early) >= 1 and (dev_early["track_id"] == "early_cutin_veh").any()
    cov_rep = json.loads(out["roi_coverage_report"].read_text(encoding="utf-8"))
    assert cov_rep["event_coverage"] == pytest.approx(1.0)

    # Early frames outside ROI (x = -5m and x = 40m at t in [30, 45]) but t_cross inside ROI -> event passes!
    rel = np.load(ws["cache_val"] / "rel_xy.npy")
    rel[0, 0, 30:38, 0] = -5.0
    rel[0, 0, 38:46, 0] = 40.0
    np.save(ws["cache_val"] / "rel_xy.npy", rel)
    overtake_cov = check_roi_coverage(
        ws["cache_val"], ws["val_labels_csv"], tmp_path / "overtake_cov.json", enforce=True,
    )
    assert overtake_cov["event_coverage"] == pytest.approx(1.0)
    assert float(overtake_cov["frame_coverage"]) < 1.0
    assert float(overtake_cov["bev_frame_coverage"]) < 1.0

    # Overlapping seq_id between train-0 and train-3 must fail disjointness check
    t3_seq = pd.read_parquet(ws["cache_root"] / "train-3" / "seq_ids.parquet")
    t0_seq = pd.read_parquet(ws["cache_root"] / "train-0" / "seq_ids.parquet")
    t3_seq.loc[0, "seq_id"] = t0_seq.loc[0, "seq_id"]
    t3_seq.to_parquet(ws["cache_root"] / "train-3" / "seq_ids.parquet", index=False)
    with pytest.raises(ValueError, match="disjoint"):
        build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "bad_splits")

    # Move cutin_veh outside ROI at all frames in val (still inside BEV x<=50) -> enforce=True must raise ValueError
    rel[0, 0, :, 0] = 45.0
    np.save(ws["cache_val"] / "rel_xy.npy", rel)
    with pytest.raises(ValueError, match="Positive cut_in event outside ROI gate"):
        check_roi_coverage(ws["cache_val"], ws["val_labels_csv"], tmp_path / "cov.json", enforce=True)

    # Fast overtaking from behind (<10 frames in BEV x>=0) is BEV-ineligible, not dropped by ROI gate
    rel[0, 0, :, 0] = -5.0
    rel[0, 0, 53:56, 0] = 1.0
    np.save(ws["cache_val"] / "rel_xy.npy", rel)
    inelig_cov = check_roi_coverage(
        ws["cache_val"], ws["val_labels_csv"], tmp_path / "inelig_cov.json", enforce=True,
    )
    assert inelig_cov["n_bev_ineligible_events"] == 1 and inelig_cov["uncovered_events"] == []


def test_error_taxonomy_counts_blocked_fp_fn_and_uses_49_step_curve(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    # Set val_0002 to exactly 4.95 deg over 49 steps (straight) and val_0003 to 5.05 deg over 49 steps (curve)
    pose = np.load(ws["cache_val"] / "ego_pose.npy")
    n_steps = pose.shape[1]
    pose[2, :, 2] = np.arange(n_steps) * np.deg2rad(4.95 / 49.0)
    pose[3, :, 2] = np.arange(n_steps) * np.deg2rad(5.05 / 49.0)
    np.save(ws["cache_val"] / "ego_pose.npy", pose)

    val_seq_2 = "val_0002"
    val_seq_3 = "val_0003"
    m3_csv, m6_csv, m6_pq = tmp_path / "m3.csv", tmp_path / "m6.csv", tmp_path / "m6.parquet"
    pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "alarm": 1},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "alarm": 1},
        {"seq_id": val_seq_2, "track_id": "curve_veh_2", "timestep": 40, "alarm": 1},
        {"seq_id": val_seq_3, "track_id": "curve_veh_3", "timestep": 40, "alarm": 1},
    ]).to_csv(m3_csv, index=False)
    pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "alarm": 0},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "alarm": 0},
        {"seq_id": val_seq_2, "track_id": "curve_veh_2", "timestep": 40, "alarm": 1},
        {"seq_id": val_seq_3, "track_id": "curve_veh_3", "timestep": 40, "alarm": 0},
    ]).to_csv(m6_csv, index=False)
    pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "prob": 0.10},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "prob": 0.05},
        {"seq_id": val_seq_2, "track_id": "curve_veh_2", "timestep": 40, "prob": 0.72},
        {"seq_id": val_seq_3, "track_id": "curve_veh_3", "timestep": 40, "prob": 0.08},
    ]).to_parquet(m6_pq, index=False)

    tax_p, cases_p = classify_error_and_success_cases(
        ws["cache_val"],
        ws["val_labels_csv"],
        ws["val_hardneg_csv"],
        m3_csv,
        m6_csv,
        m6_pq,
        tmp_path / "tables",
        exclude_csvs=[],
    )
    tax = pd.read_csv(tax_p)
    cases = pd.read_csv(cases_p)
    assert tuple(tax.columns) == ERROR_TAXONOMY_COLS
    assert tuple(cases.columns) == ERROR_CASE_COLS
    assert int(tax.loc[tax["category"] == "hardneg_fp_blocked", "count"].sum()) >= 1
    assert int(tax.loc[tax["category"] == "missed_cutin_fn", "count"].sum()) >= 1
    # val_0003 (5.05 deg over 49 steps) is curve_fp_blocked; val_0002 (4.95 deg over 49 steps) is remaining_fp_straight
    assert int(tax.loc[tax["category"] == "curve_fp_blocked", "count"].sum()) == 1
    assert int(tax.loc[tax["category"] == "remaining_fp_straight", "count"].sum()) == 1
    assert int(tax.loc[tax["category"] == "remaining_fp_curve", "count"].sum()) == 0
    assert set(cases.loc[cases["case_type"] == "curve_fp_blocked", "seq_id"]) == {val_seq_3}
    assert set(cases.loc[cases["case_type"] == "remaining_fp_straight", "seq_id"]) == {val_seq_2}
