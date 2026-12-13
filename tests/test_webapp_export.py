import json
from pathlib import Path

import numpy as np
import pandas as pd

from tsum.eval.case_plots import plot_error_cases
from tsum.schema import AV2_ATTRIBUTION, CURVE_STEPS, ERROR_CASE_COLS, WEBAPP_BUNDLE_REQUIRED_KEYS, make_mock_workspace
from tsum.webapp_export import (
    _mock_model_preds,
    export_webapp_bundle,
    max_yaw_change_5s,
    normalize_id,
    vote_alarm_tables,
)


def test_webapp_bundle_schema_and_seeded_order(tmp_path):
    # Review Focus #5: 번들 스키마·AV2 라이선스 문구·시드 재현성·Spacebar 디바운스 코드 검증
    ws = make_mock_workspace(tmp_path, n_seqs=6)
    out = export_webapp_bundle(
        ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
        model_preds={}, out_json=tmp_path / "bundle.json",
        n_cutin=1, n_hardneg=1, n_curve=1, seed=42,
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    assert tuple(data.keys()) == WEBAPP_BUNDLE_REQUIRED_KEYS
    assert AV2_ATTRIBUTION in data["meta"]["attribution"]
    assert len(data["scenarios"]) >= 1
    root = Path(__file__).resolve().parents[1]
    html = (root / "webapp/index.html").read_text(encoding="utf-8")
    js = (root / "webapp/app.js").read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in html
    assert "mulberry32" in js.lower() and "e.repeat" in js  # 시드 PRNG 및 키 연타 방지


def test_plot_error_cases_creates_pngs(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    cases = tmp_path / "error_cases.csv"
    pd.DataFrame([{
        "case_type": "curve_fp_blocked", "seq_id": ws["cutin_seq_id"],
        "track_id": "cutin_veh", "t_cross_idx": 55,
        "m3_alarm_count": 3, "m6_max_prob": 0.12, "note": "mock",
    }], columns=ERROR_CASE_COLS).to_csv(cases, index=False)
    figs = plot_error_cases(cases, ws["cache_val"], {}, tmp_path / "figs", max_per_category=1)
    assert len(figs) == 1 and figs[0].suffix == ".png" and figs[0].stat().st_size > 0


def _mock_preds(ws, seq_ids_tracks, n_steps=110):
    rows = []
    for seq_id, track_id in seq_ids_tracks:
        for t in range(20, n_steps):
            prob = float(np.clip((t - 30) / 30.0, 0.0, 1.0))
            rows.append((seq_id, track_id, t, prob, int(prob >= 0.5)))
    return pd.DataFrame(rows, columns=["seq_id", "track_id", "timestep", "prob", "alarm"])


def test_webapp_bundle_stratified_types_and_reproducible(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=6)
    preds = _mock_model_preds(ws["cache_val"])
    kwargs = dict(model_preds={"M3": preds["M3"], "M6": preds["M6"]}, n_cutin=15, n_hardneg=15, n_curve=10, seed=7,
                  model_info={"M6": {"threshold": 0.42, "label": "E2-CutIn"}})
    a = export_webapp_bundle(ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
                             out_json=tmp_path / "a.json", **kwargs)
    b = export_webapp_bundle(ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
                             out_json=tmp_path / "b.json", **kwargs)
    assert a.read_bytes() == b.read_bytes()  # 동일 시드 → 바이트 단위 동일 번들

    data = json.loads(a.read_text(encoding="utf-8"))
    by_type = {}
    for sc in data["scenarios"]:
        by_type.setdefault(sc["type"], []).append(sc)
    # 요청 수보다 실제 후보가 적으면 가용 최대치만 담되 유형 태그는 유지
    assert len(by_type["cut_in"]) == 1
    # 실제 끼어들기 시퀀스(encroach_veh)는 함정 후보에서 제외 → hn_veh 1건만
    assert [sc["track_id"] for sc in by_type["hard_negative"]] == ["hn_veh"]
    assert len(by_type["curve"]) >= 1
    meta = data["meta"]
    assert meta["version"] == 2
    assert meta["counts"]["requested"] == {"cut_in": 15, "hard_negative": 15, "curve": 10}
    assert meta["models"] == ["M3", "M6"]
    assert meta["models_info"]["M3"] == {"kind": "alarm", "threshold": None, "label": "M3"}
    assert meta["models_info"]["M6"] == {"kind": "prob", "threshold": 0.42, "label": "E2-CutIn"}
    assert len({sc["id"] for sc in data["scenarios"]}) == len(data["scenarios"])

    cut = by_type["cut_in"][0]
    assert cut["t_cross"] == 55 and cut["t_ref"] == 55 and cut["label_window"] == [30, 55]
    assert cut["decision_frame"] == cut["t_ref"] - cut["t0"]
    n = cut["n_frames"]
    assert len(cut["ego"]["speed"]) == n and len(cut["ego"]["kappa"]) == n and len(cut["ego"]["pose"]) == n
    assert cut["ego"]["pose"][cut["decision_frame"]] == [0.0, 0.0, 0.0]
    target = [ag for ag in cut["agents"] if ag["is_target"]]
    assert len(target) == 1 and target[0]["track_id"] == "cutin_veh"
    assert len(target[0]["xy"]) == n and len(target[0]["yaw"]) == n
    m6 = cut["predictions"]["M6"]
    assert len(m6["prob"]) == n and len(m6["alarm"]) == n
    assert cut["predictions"]["M3"]["prob"] is None

    hn = by_type["hard_negative"][0]
    assert hn["label_window"] is None and hn["t_cross"] is None and hn["t_event"] == 55
    for sc in by_type["curve"]:
        assert sc["t_cross"] is None and sc["label_window"] is None
        assert sc["max_yaw_change_deg_5s"] >= 5.0
        assert all(not ag["is_target"] or ag["track_id"].startswith("curve_veh") for ag in sc["agents"])


def test_webapp_bundle_requires_predictions_for_targets(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=6)
    preds = _mock_preds(ws, [(ws["cutin_seq_id"], "cutin_veh"), (ws["hardneg_seq_id"], "hn_veh")])
    kw = dict(n_cutin=15, n_hardneg=15, n_curve=10, seed=7)
    strict = json.loads(export_webapp_bundle(ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
                                             {"M6": preds}, tmp_path / "s.json", **kw).read_text(encoding="utf-8"))
    loose = json.loads(export_webapp_bundle(ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
                                            {"M6": preds}, tmp_path / "l.json", require_preds=False,
                                            **kw).read_text(encoding="utf-8"))
    # 곡선 후보 차량에는 예측이 없으므로 기본값(require_preds=True)에서는 빠진다
    assert strict["meta"]["counts"]["actual"]["curve"] == 0
    assert loose["meta"]["counts"]["actual"]["curve"] >= 1


def test_webapp_bundle_ids_nonfinite_and_vote(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    preds = _mock_preds(ws, [(ws["cutin_seq_id"], "cutin_veh")])
    preds.loc[preds["timestep"] == 50, "prob"] = float("inf")
    out = export_webapp_bundle(ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"], {"M6": preds},
                               tmp_path / "b.json", n_cutin=1, n_hardneg=0, n_curve=0)
    text = out.read_text(encoding="utf-8")
    assert "Infinity" not in text and "NaN" not in text
    cut = json.loads(text)["scenarios"][0]
    assert cut["predictions"]["M6"]["prob"][50 - cut["t0"]] is None

    assert normalize_id("123.0") == "123" and normalize_id("007") == "007" and normalize_id(" ab ") == "ab"
    key = pd.DataFrame({"seq_id": ["s"] * 3, "track_id": ["1.0"] * 3, "timestep": [20, 21, 22]})
    seeds = [key.assign(alarm=a) for a in ([1, 0, 1], [1, 1, 0], [0, 0, 1])]
    voted = vote_alarm_tables(seeds, min_votes=2)
    assert voted["alarm"].tolist() == [1, 0, 1] and voted["track_id"].tolist() == ["1"] * 3


def test_webapp_bundle_rejects_missing_label_columns(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    bad = tmp_path / "bad.csv"
    pd.DataFrame([{"seq_id": "x", "track_id": "y"}]).to_csv(bad, index=False)
    try:
        export_webapp_bundle(ws["cache_val"], bad, ws["val_hardneg_csv"], {}, tmp_path / "x.json")
    except ValueError as exc:
        assert "labels_csv" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("missing label columns must raise ValueError")


def test_plot_error_cases_skips_missing_tracks(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    cases = tmp_path / "error_cases.csv"
    pd.DataFrame([
        {"case_type": "missed_cutin_fn", "seq_id": ws["cutin_seq_id"], "track_id": "no_such_track",
         "t_cross_idx": 55, "m3_alarm_count": 0, "m6_max_prob": 0.1, "note": "missing"},
        {"case_type": "missed_cutin_fn", "seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh",
         "t_cross_idx": None, "m3_alarm_count": 0, "m6_max_prob": 0.1, "note": "ok"},
    ], columns=ERROR_CASE_COLS).to_csv(cases, index=False)
    figs = plot_error_cases(cases, ws["cache_val"], _mock_model_preds(ws["cache_val"]), tmp_path / "figs",
                            max_per_category=1)
    assert len(figs) == 1 and "cutin_veh" in figs[0].name
    skipped = pd.read_csv(tmp_path / "figs" / "skipped_cases.csv")
    assert skipped["track_id"].tolist() == ["no_such_track"]


def test_webapp_dual_thresholds_and_late_tcross_support(tmp_path):
    # Review Focus #5: late t_cross=95 (and 99) included, dual thresholds preserved alongside alarm+prob,
    # and app.js does NOT hide threshold lines when pred.alarm exists.
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    lbl = pd.read_csv(ws["val_labels_csv"])
    lbl.loc[0, ["t_start_idx", "t_cross_idx", "t_end_idx"]] = [70, 95, 95]
    late_lbl = tmp_path / "late_labels.csv"
    lbl.to_csv(late_lbl, index=False)
    m6_df = pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": t, "prob": 0.65, "alarm": 1}
        for t in range(70, 96)
    ])
    out = export_webapp_bundle(
        ws["cache_val"], late_lbl, ws["val_hardneg_csv"],
        model_preds={"M6": m6_df}, out_json=tmp_path / "bundle.json",
        n_cutin=1, n_hardneg=1, n_curve=1, seed=42,
        model_info={"M6": {"label": "M6", "threshold": 0.25, "thresholds": {"high_recall": 0.25, "balanced": 0.60}}},
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    cutins = [s for s in data["scenarios"] if s["type"] == "cut_in"]
    assert len(cutins) == 1 and cutins[0]["t_cross"] == 95
    assert data["meta"]["models_info"]["M6"]["thresholds"] == {"high_recall": 0.25, "balanced": 0.60}

    lbl.loc[0, ["t_start_idx", "t_cross_idx", "t_end_idx"]] = [74, 99, 99]
    lbl.to_csv(late_lbl, index=False)
    m6_99 = pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": t, "prob": 0.70, "alarm": 1}
        for t in range(74, 100)
    ])
    out99 = export_webapp_bundle(
        ws["cache_val"], late_lbl, ws["val_hardneg_csv"],
        model_preds={"M6": m6_99}, out_json=tmp_path / "bundle99.json",
        n_cutin=1, n_hardneg=0, n_curve=0, seed=42,
    )
    assert json.loads(out99.read_text(encoding="utf-8"))["scenarios"][0]["t_cross"] == 99

    root = Path(__file__).resolve().parents[1]
    js = (root / "webapp/app.js").read_text(encoding="utf-8")
    html = (root / "webapp/index.html").read_text(encoding="utf-8")
    assert "!pred.alarm" not in js
    assert "high_recall" in js and "balanced" in js
    assert "false: '오경보'" in js
    assert "예고" in js and "확정" in js
    assert "result-stages" in html and "result-stages" in js


def test_webapp_platt_calibration_monotonic_and_preserves_alarms(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    preds = _mock_preds(ws, [(ws["cutin_seq_id"], "cutin_veh")])
    cal = {"M6": {"a": 1.4, "b": -0.8}}
    raw_info = {"M6": {"label": "M6", "thresholds": {"high_recall": 0.25, "balanced": 0.60}}}

    out = export_webapp_bundle(
        ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
        model_preds={"M6": preds}, out_json=tmp_path / "cal.json",
        n_cutin=1, n_hardneg=0, n_curve=0, seed=42,
        model_info=raw_info, platt_calibrators=cal,
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    info = data["meta"]["models_info"]["M6"]
    hr_cal = info["thresholds"]["high_recall"]
    bal_cal = info["thresholds"]["balanced"]
    assert 0.0 < hr_cal < bal_cal < 1.0
    assert info["threshold"] == hr_cal
    m6_pred = data["scenarios"][0]["predictions"]["M6"]
    sc0 = data["scenarios"][0]
    t0, n = sc0["t0"], sc0["n_frames"]
    expected_alarm = [None] * (20 - t0) + [
        int(np.clip((t - 30) / 30.0, 0.0, 1.0) >= 0.5) for t in range(max(20, t0), t0 + n)
    ]
    assert m6_pred["alarm"] == expected_alarm
    # Raw prob=0.5 at timestep 45 -> sigmoid(1.4 * 0 - 0.8) = sigmoid(-0.8) ~= 0.310026
    idx45 = 45 - t0
    assert abs(m6_pred["prob"][idx45] - (1.0 / (1.0 + np.exp(0.8)))) < 1e-5

    try:
        export_webapp_bundle(
            ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
            model_preds={"M6": preds}, out_json=tmp_path / "bad.json",
            n_cutin=1, n_hardneg=0, n_curve=0,
            platt_calibrators={"M6": {"a": -1.0, "b": 0.0}},
        )
    except ValueError as exc:
        assert "Platt" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("non-positive Platt slope must raise ValueError")


def test_webapp_export_avoids_full_scan_uses_49_step_curve_and_plots_thresholds(tmp_path, monkeypatch):
    # Verify CURVE_STEPS=49 alignment
    ego = np.zeros((1, 110, 3), dtype=np.float64)
    ego[0, 49, 2] = np.radians(6.0)
    assert np.degrees(max_yaw_change_5s(ego)[0]) >= 5.0
    assert CURVE_STEPS == 49

    ws = make_mock_workspace(tmp_path, n_seqs=4)
    # Build large unchosen seq predictions (2,000 rows) to ensure neither export nor case_plots scans them row-by-row
    cutin_rows = _mock_preds(ws, [(ws["cutin_seq_id"], "cutin_veh")])
    unchosen = pd.DataFrame({
        "seq_id": ["unchosen_seq"] * 2000,
        "track_id": [f"t_{i}" for i in range(2000)],
        "timestep": [50] * 2000,
        "prob": [0.2] * 2000,
        "alarm": [0] * 2000,
    })
    big_preds = pd.concat([cutin_rows, unchosen], ignore_index=True)

    import tsum.webapp_export as we
    import tsum.eval.case_plots as cp

    calls = 0
    orig_norm = we.normalize_id

    def counted_norm(val):
        nonlocal calls
        calls += 1
        return orig_norm(val)

    monkeypatch.setattr(we, "normalize_id", counted_norm)
    monkeypatch.setattr(cp, "normalize_id", counted_norm)

    export_webapp_bundle(
        ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
        model_preds={"M6": big_preds}, out_json=tmp_path / "fast.json",
        n_cutin=1, n_hardneg=0, n_curve=0, require_preds=True,
    )
    assert calls < 400  # 2,000 unchosen rows were never normalized row-by-row

    calls = 0
    cases = tmp_path / "error_cases.csv"
    pd.DataFrame([{
        "case_type": "hardneg_fp_blocked", "seq_id": ws["cutin_seq_id"],
        "track_id": "cutin_veh", "t_cross_idx": 55,
        "m3_alarm_count": 2, "m6_max_prob": 0.85, "note": "dual-lines",
    }], columns=ERROR_CASE_COLS).to_csv(cases, index=False)
    figs = plot_error_cases(
        cases, ws["cache_val"], {"M3": cutin_rows, "M6": big_preds}, tmp_path / "figs",
        max_per_category=1,
        thresholds={"M6": {"op_high_recall": 0.25, "op_balanced": 0.60}},
    )
    assert len(figs) == 1 and figs[0].stat().st_size > 0
    assert calls < 500
