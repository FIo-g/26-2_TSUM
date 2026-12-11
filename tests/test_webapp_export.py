import json
from pathlib import Path

import numpy as np
import pandas as pd

from tsum.eval.case_plots import plot_error_cases
from tsum.schema import AV2_ATTRIBUTION, ERROR_CASE_COLS, WEBAPP_BUNDLE_REQUIRED_KEYS, make_mock_workspace
from tsum.webapp_export import export_webapp_bundle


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
    preds = _mock_preds(ws, [(ws["cutin_seq_id"], "cutin_veh"), (ws["hardneg_seq_id"], "hn_veh")])
    m3 = preds[["seq_id", "track_id", "timestep", "alarm"]]
    kwargs = dict(model_preds={"M3": m3, "M6": preds}, n_cutin=15, n_hardneg=15, n_curve=10, seed=7)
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
    assert len(by_type["hard_negative"]) == 2
    assert len(by_type["curve"]) >= 1
    assert data["meta"]["counts"]["requested"] == {"cut_in": 15, "hard_negative": 15, "curve": 10}
    assert data["meta"]["models"] == ["M3", "M6"]

    cut = by_type["cut_in"][0]
    assert cut["t_cross"] == 55 and cut["label_window"] == [30, 55]
    n = cut["n_frames"]
    assert len(cut["ego"]["speed"]) == n and len(cut["ego"]["kappa"]) == n
    target = [ag for ag in cut["agents"] if ag["is_target"]]
    assert len(target) == 1 and target[0]["track_id"] == "cutin_veh" and len(target[0]["xy"]) == n
    m6 = cut["predictions"]["M6"]
    assert len(m6["prob"]) == n and len(m6["alarm"]) == n
    assert cut["predictions"]["M3"]["prob"] is None

    for sc in by_type["curve"]:
        assert sc["t_cross"] is None and sc["label_window"] is None
        assert sc["max_yaw_change_deg_5s"] >= 5.0
        assert all(not ag["is_target"] or ag["track_id"].startswith("curve_veh") for ag in sc["agents"])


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
