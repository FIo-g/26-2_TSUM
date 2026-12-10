import json

import numpy as np
import pandas as pd
import pytest

from tsum.eval.error_taxonomy import (
    alarm_episodes, classify_error_and_success_cases, curve_scene_flags,
)
from tsum.labels.extract import (
    _ego_lane_change, _speed, extract_scenario_labels, extract_split_labels, verify_val_parity,
)
from tsum.labels.split import build_train_fit_dev_splits, check_roi_coverage
from tsum.schema import (
    AV2_ATTRIBUTION, ERROR_CASE_COLS, ERROR_TAXONOMY_COLS, EXCLUDE_COLS, HARDNEG_COLS, LABEL_COLS,
    make_mock_workspace, roi_mask,
)

PRED = ["seq_id", "track_id", "timestep", "alarm"]


def _scenario(ws, seq_id):
    d = ws["av2_val"] / seq_id
    return d / f"scenario_{seq_id}.parquet", d / f"log_map_archive_{seq_id}.json"


def _labels_path(ws):
    return ws["labels_train_dir"] / "labels_v0.3.1.csv"


def _append_labels(ws, rows):
    p = _labels_path(ws)
    df = pd.concat([pd.read_csv(p, dtype=str), pd.DataFrame(rows, columns=LABEL_COLS).astype(str)])
    df.to_csv(p, index=False)


# ---------------------------------------------------------------- Task 2: label extraction

def test_extract_scenario_labels_identifies_cutin_and_hardneg(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    labels, hardnegs, frags = extract_scenario_labels(*_scenario(ws, ws["cutin_seq_id"]), ws["sehyun_dir"])
    df_l = pd.DataFrame(labels, columns=LABEL_COLS)
    df_h = pd.DataFrame(hardnegs, columns=HARDNEG_COLS)
    assert (df_l["event_type"] == "cut_in").any()
    assert ((df_h["reason"] == "crossing") | (df_h["reason"] == "lane_encroachment")).any()
    cut = df_l[df_l["event_type"] == "cut_in"].iloc[0]
    assert (cut["track_id"], int(cut["t_cross_idx"]), int(cut["t_start_idx"])) == ("cutin_veh", 55, 30)
    assert frags == []


def test_extract_split_labels_matches_reference_val(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    out = extract_split_labels(ws["av2_val"], tmp_path / "out", ws["sehyun_dir"], workers=1)
    assert set(out) == {"labels", "hard_negatives", "exclude_early", "exclude_20m", "exclude_frag"}
    assert tuple(pd.read_csv(out["labels"]).columns) == LABEL_COLS
    assert tuple(pd.read_csv(out["hard_negatives"]).columns) == HARDNEG_COLS
    for key in ("exclude_early", "exclude_20m", "exclude_frag"):
        assert tuple(pd.read_csv(out[key]).columns) == EXCLUDE_COLS
    rep = verify_val_parity(
        out["labels"], ws["val_labels_csv"], strict=True,
        extracted_hardneg_csv=out["hard_negatives"], reference_hardneg_csv=ws["val_hardneg_csv"],
    )
    assert rep["passed"] and rep["recall"] == 1.0 and rep["precision"] == 1.0
    assert rep["hard_negatives"]["recall"] == 1.0 and rep["hard_negatives"]["precision"] == 1.0


def test_verify_val_parity_reports_label_and_hardneg_mismatch(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    bad = tmp_path / "bad.csv"
    pd.DataFrame([(ws["cutin_seq_id"], "cutin_veh", "cut_in", 31, 56, 56, "left", "v0.3.1")],
                 columns=LABEL_COLS).to_csv(bad, index=False)
    rep = verify_val_parity(bad, ws["val_labels_csv"])
    assert not rep["passed"] and rep["n_match"] == 0
    assert len(rep["missing"]) == 1 and len(rep["extra"]) == 1
    with pytest.raises(ValueError):
        verify_val_parity(bad, ws["val_labels_csv"], strict=True)
    # 라벨은 일치해도 어려운 음성이 빠지면 실패해야 한다
    empty_hn = tmp_path / "hn.csv"
    pd.DataFrame(columns=HARDNEG_COLS).to_csv(empty_hn, index=False)
    rep = verify_val_parity(ws["val_labels_csv"], ws["val_labels_csv"],
                            extracted_hardneg_csv=empty_hn, reference_hardneg_csv=ws["val_hardneg_csv"])
    assert rep["recall"] == 1.0 and not rep["passed"]


class _StraightLanes:
    """Projection onto the y=0 centerline with a 3.5 m lane (av2_lanes.project signature)."""

    @staticmethod
    def project(points, line, hl, hr, inter=None):
        n = len(points)
        return points[:, 1].astype(float), np.full(n, 3.5), np.zeros(n), np.zeros(n, bool), points[:, 1]


def test_ego_lane_change_is_geometric_and_survives_segment_gaps():
    n = 60
    ego_xy = np.column_stack([np.arange(n, dtype=float), np.zeros(n)])
    ego_xy[30:, 1] = 3.5  # 30번 프레임에 옆 차로로 이동
    segs = ["A"] * 29 + [None] + ["B"] * 30  # 지도 매칭이 한 프레임 끊겨도
    corridors = {"A": (None, None, None, None)}
    flag = _ego_lane_change(_StraightLanes, corridors, segs, ego_xy, np.ones(n, bool), margin=20)
    assert flag[10] and flag[28]  # t+20 안에 경계 이탈 → 차선 변경
    assert not flag[5]  # [0, 25] 전부 차로 안


def test_speed_bridges_observation_gaps():
    xy = np.column_stack([np.arange(10, dtype=float) * 0.05, np.zeros(10)])  # 0.5 m/s 저속
    obs = np.ones(10, bool)
    obs[5] = False
    xy[5] = np.nan
    sp = _speed(xy, obs)
    assert np.isnan(sp[5])
    assert np.all(np.isfinite(sp[obs])) and np.allclose(sp[obs], 0.5)


# ---------------------------------------------------------------- Task 2: split / ROI gate

def test_verify_val_parity_and_fit_dev_disjoint_and_tcross_rule(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=6)
    out = build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "splits")
    fit_ids = set(out["fit_seqs"].read_text().splitlines())
    dev_ids = set(out["dev_seqs"].read_text().splitlines())
    assert fit_ids.isdisjoint(dev_ids)
    assert "0000_0000" in fit_ids and "3000_0000" in dev_ids
    dev_early = pd.read_csv(out["dev_exclude_early"], dtype=str)
    assert tuple(dev_early.columns) == EXCLUDE_COLS
    assert set(zip(dev_early["seq_id"], dev_early["track_id"])) == {("3000_0000", "early_cutin_veh")}
    report = json.loads(out["roi_coverage_report"].read_text(encoding="utf-8"))
    assert report["passed"] and report["attribution"] == AV2_ATTRIBUTION
    assert (report["n_fit_cut_in"], report["n_dev_cut_in"]) == (1, 2)


def test_train_fit_keeps_early_tcross_positive(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    # train-fit의 t_cross < 44 양성은 제외 목록에 들어가지 않고 양성으로 남아야 한다
    _append_labels(ws, [("0000_0000", "hn_veh", "cut_in", 10, 35, 35, "left", "v0.3.1")])
    out = build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "splits")
    report = json.loads(out["roi_coverage_report"].read_text(encoding="utf-8"))
    assert report["n_fit_cut_in"] == 2 and report["n_fit_cut_in_t_cross_lt_44"] == 1
    dev_early = pd.read_csv(out["dev_exclude_early"], dtype=str)
    assert "0000_0000" not in set(dev_early["seq_id"])


def test_split_excludes_ambiguous_tracks_and_handles_no_positive(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    _append_labels(ws, [("0000_0000", "cutin_veh", "cut_in_ambiguous", 50, 75, 75, "left", "v0.3.1")])
    out = build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "s1")
    report = json.loads(out["roi_coverage_report"].read_text(encoding="utf-8"))
    assert report["n_fit_cut_in"] == 0
    pd.DataFrame(columns=LABEL_COLS).to_csv(_labels_path(ws), index=False)
    out = build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "s2")
    assert json.loads(out["roi_coverage_report"].read_text(encoding="utf-8"))["passed"]


def test_train_fit_dev_disjoint_scenarios(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    p = ws["cache_root"] / "train-3" / "seq_ids.parquet"
    df = pd.read_parquet(p)
    df.loc[df.index[-1], "seq_id"] = "0000_0001"  # train-3에 train-0 seq_id를 심어 누수 생성
    df.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="leakage"):
        build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "splits")


def test_roi_gate_captures_all_positives(tmp_path):
    # Review Focus #3: 양성 라벨 창이 1건이라도 ROI 밖에 있으면 ValueError를 발생시켜야 한다
    assert roi_mask(np.array([15.0, 36.5]), np.array([2.0, 2.0]), np.array([True, True])).tolist() == [True, False]
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    p = ws["cache_root"] / "train-0" / "rel_xy.npy"
    rel = np.load(p)
    rel[0, 0, 40, 0] = 36.5  # cutin_veh 양성 창 [30, 55] 내부 프레임을 ROI 밖으로
    np.save(p, rel)
    with pytest.raises(ValueError, match="outside ROI"):
        build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "splits")
    report = json.loads((tmp_path / "splits" / "roi_coverage_report.json").read_text(encoding="utf-8"))
    assert not report["passed"]
    assert report["shards"]["train-0"]["n_frames_outside_roi"] == 1


def test_roi_gate_fails_on_unverifiable_positives(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    _append_labels(ws, [("0000_0001", "ghost_veh", "cut_in", 30, 55, 55, "left", "v0.3.1")])
    with pytest.raises(ValueError, match="not verifiable"):
        build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "s1")
    build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "s2", allow_unverified=True)

    ws2 = make_mock_workspace(tmp_path / "w2", n_seqs=3)
    p = ws2["cache_root"] / "train-0" / "valid.npy"
    valid = np.load(p)
    valid[0, 0, 19:56] = False  # 양성 창의 관측 프레임이 0개
    np.save(p, valid)
    with pytest.raises(ValueError, match="not verifiable"):
        build_train_fit_dev_splits(ws2["cache_root"], ws2["labels_train_dir"], tmp_path / "s3")


def test_check_roi_coverage_for_mf_val(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    rep = check_roi_coverage(ws["cache_val"], ws["val_labels_csv"], tmp_path / "val_roi.json")
    assert rep["passed"] and rep["n_positive_windows_checked"] == 1
    rel = np.load(ws["cache_val"] / "rel_xy.npy")
    rel[0, 0, 50, 1] = 9.0
    np.save(ws["cache_val"] / "rel_xy.npy", rel)
    with pytest.raises(ValueError, match="outside ROI"):
        check_roi_coverage(ws["cache_val"], ws["val_labels_csv"], tmp_path / "val_roi.json")


# ---------------------------------------------------------------- Task 9: error taxonomy

def _write_preds(tmp_path, m3_rows, m6_rows, prob=None):
    m3_csv, m6_csv, m6_pq = tmp_path / "m3.csv", tmp_path / "m6.csv", tmp_path / "m6.parquet"
    pd.DataFrame(m3_rows, columns=PRED).to_csv(m3_csv, index=False)
    m6 = pd.DataFrame(m6_rows, columns=PRED)
    m6.to_csv(m6_csv, index=False)
    probs = prob if prob is not None else np.where(m6["alarm"] == 1, 0.9, 0.1)
    m6.assign(prob=probs).drop(columns="alarm").to_parquet(m6_pq, index=False)
    return m3_csv, m6_csv, m6_pq


def _taxonomy(ws, tmp_path, m3_csv, m6_csv, m6_pq, **kw):
    tax_path, cases_path = classify_error_and_success_cases(
        ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
        m3_csv, m6_csv, m6_pq, tmp_path / "tables", **kw)
    return (pd.read_csv(tax_path).set_index(["category", "subset"])["count"],
            pd.read_csv(cases_path, dtype={"seq_id": str, "track_id": str}), tax_path, cases_path)


def test_alarm_episodes_and_curve_flags(tmp_path):
    pred = pd.DataFrame({
        "seq_id": ["a"] * 6 + ["b"] * 2, "track_id": ["1"] * 8,
        "timestep": [1, 2, 3, 5, 6, 9, 1, 2], "alarm": [1, 1, 0, 1, 1, 1, 1, 1],
    })
    eps = alarm_episodes(pred)
    assert list(zip(eps["seq_id"], eps["start"], eps["end"])) == [
        ("a", 1, 2), ("a", 5, 6), ("a", 9, 9), ("b", 1, 2)]
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    flags = curve_scene_flags(ws["cache_val"])
    assert flags[ws["cutin_seq_id"]] is False and flags[ws["hardneg_seq_id"]] is False
    assert flags["val_0002"] is True


def test_error_taxonomy_counts_blocked_fp_and_fn(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    c, h = ws["cutin_seq_id"], ws["hardneg_seq_id"]
    # m3는 어려운 음성 차량(hn_veh)에서 오경보, m6는 차단 + cutin_veh 미탐(FN) 가정
    files = _write_preds(tmp_path,
                         [(c, "cutin_veh", 40, 1), (h, "hn_veh", 40, 1)],
                         [(c, "cutin_veh", 40, 0), (h, "hn_veh", 40, 0)], prob=[0.10, 0.05])
    tax, cases, tax_path, cases_path = _taxonomy(ws, tmp_path, *files)
    assert tuple(pd.read_csv(tax_path).columns) == ERROR_TAXONOMY_COLS
    assert tuple(pd.read_csv(cases_path).columns) == ERROR_CASE_COLS
    assert tax[("hardneg_fp_blocked", "all")] == 1 and tax[("hardneg_fp_blocked", "straight")] == 1
    assert tax[("missed_cutin_fn", "all")] == 1
    assert tax[("curve_fp_blocked", "curve")] == 0
    hn_case = cases[cases["case_type"] == "hardneg_fp_blocked"].iloc[0]
    assert (hn_case["track_id"], int(hn_case["t_cross_idx"]), int(hn_case["m3_alarm_count"])) == ("hn_veh", 55, 1)


def test_error_taxonomy_curve_blocked_and_remaining_fp(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    m3 = [("val_0002", "curve_veh_2", t, 1) for t in range(20, 25)]
    m3 += [("val_0003", "curve_veh_3", t, 1) for t in range(30, 33)]
    m6 = [("val_0002", "curve_veh_2", t, 0) for t in range(20, 25)]  # M6 차단
    m6 += [("val_0003", "curve_veh_3", t, 1) for t in range(30, 33)]  # M6 잔여 곡선 FP
    m6 += [(ws["cutin_seq_id"], "cutin_veh", 50, 1)]  # 탐지 성공 → FN 아님
    tax, cases, *_ = _taxonomy(ws, tmp_path, *_write_preds(tmp_path, m3, m6))
    assert tax[("curve_fp_blocked", "curve")] == 1
    assert tax[("remaining_fp_curve", "curve")] == 1
    assert tax[("remaining_fp_straight", "straight")] == 0
    assert tax[("missed_cutin_fn", "all")] == 0
    assert set(cases["case_type"]) == {"curve_fp_blocked", "remaining_fp_curve"}
    # 통과 시점이 없는 오경보는 -1이 아니라 빈 값이어야 Track 5 case_plots가 경고 시점을 기준으로 그린다
    assert cases["t_cross_idx"].isna().all()


def test_error_taxonomy_rejects_missing_m6_predictions(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    files = _write_preds(tmp_path, [("val_0002", "curve_veh_2", 20, 1)], [])
    with pytest.raises(ValueError, match="missing"):
        _taxonomy(ws, tmp_path, *files)


def test_error_taxonomy_main_population_and_input_contract(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    c = ws["cutin_seq_id"]
    # t_cross < 44 사건은 main 기본값에서 트랙째 제외 → FN으로 세지 않는다
    labels = pd.read_csv(ws["val_labels_csv"], dtype=str)
    labels.loc[0, ["t_start_idx", "t_cross_idx", "t_end_idx"]] = ["10", "35", "35"]
    labels.to_csv(ws["val_labels_csv"], index=False)
    files = _write_preds(tmp_path, [(c, "cutin_veh", 20, 0)], [(c, "cutin_veh", 20, 0)])
    tax, *_ = _taxonomy(ws, tmp_path, *files)
    assert tax[("missed_cutin_fn", "all")] == 0
    tax, *_ = _taxonomy(ws, tmp_path, *files, t_cross_min=None)
    assert tax[("missed_cutin_fn", "all")] == 1
    # 중복 예측 프레임과 잘못된 t_start는 metrics.py처럼 거부
    dup = _write_preds(tmp_path, [(c, "cutin_veh", 20, 1), (c, "cutin_veh", 20, 1)], [(c, "cutin_veh", 20, 0)])
    with pytest.raises(ValueError, match="duplicate"):
        _taxonomy(ws, tmp_path, *dup)
    labels.loc[0, "t_start_idx"] = "30"
    labels.to_csv(ws["val_labels_csv"], index=False)
    files = _write_preds(tmp_path, [(c, "cutin_veh", 20, 0)], [(c, "cutin_veh", 20, 0)])
    with pytest.raises(ValueError, match="t_start_idx"):
        _taxonomy(ws, tmp_path, *files, t_cross_min=None)


def test_error_taxonomy_normalizes_ids_and_picks_overlapping_hardneg(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    h = ws["hardneg_seq_id"]
    hn = pd.read_csv(ws["val_hardneg_csv"], dtype=str)
    hn = pd.concat([hn, pd.DataFrame([(h, "42", "95", "crossing", "15.0")], columns=HARDNEG_COLS)])
    hn = pd.concat([hn, pd.DataFrame([(h, "42", "55", "crossing", "15.0")], columns=HARDNEG_COLS)])
    hn.to_csv(ws["val_hardneg_csv"], index=False)
    # 예측의 track_id "42.0" == 라벨 "42"; 90번 경고는 [70, 95] 창과만 겹친다
    files = _write_preds(tmp_path, [(h, "42.0", 90, 1)], [(h, "42.0", 90, 0)])
    tax, cases, *_ = _taxonomy(ws, tmp_path, *files)
    assert tax[("hardneg_fp_blocked", "all")] == 1
    row = cases[cases["case_type"] == "hardneg_fp_blocked"].iloc[0]
    assert (row["track_id"], int(row["t_cross_idx"])) == ("42", 95)
