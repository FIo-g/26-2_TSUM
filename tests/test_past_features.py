import numpy as np
import pandas as pd
import pytest

from tsum.features.past_features import build_past_feature_table, extract_past_window_features
from tsum.schema import KEY_COLS, OBS_STEPS, PAST_FEATURE_COLS, make_mock_workspace


def test_past_features_schema_rebound_and_end_frame_finiteness():
    y_first = np.linspace(3.2, 1.9, 10)
    y_second = np.linspace(1.95, 2.6, 10)
    obs_xy = np.stack([np.full(20, 15.0), np.concatenate([y_first, y_second])], axis=1)
    obs_valid = np.ones(20, dtype=bool)
    obs_valid[4:7] = False
    ego_pose = np.column_stack([np.arange(110) * 1.5, np.zeros(110), np.zeros(110)])
    feats = extract_past_window_features(obs_xy, obs_valid, ego_pose, tc=105)
    assert tuple(feats) == PAST_FEATURE_COLS
    assert all(np.isfinite(list(feats.values())))
    assert feats["lat_sign_reversed"] == 1.0 and feats["rebound_delta"] > 0.5
    assert feats["obs_valid_count"] == 17.0
    assert feats["recent_gap_05"] == 0.0

    # Strict causality: mutating ego_pose[tc+1:] must produce identical features
    ego_future_mut = ego_pose.copy()
    ego_future_mut[106:, :] += 1000.0
    assert extract_past_window_features(obs_xy, obs_valid, ego_future_mut, tc=105) == feats


def test_build_past_feature_table_uses_tc_convention_and_roi(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    index_rows = np.array([[0, 29, 0], [1, 29, 0]], dtype=np.int64)  # row 0 in ROI, row 1 x=45m outside ROI
    out = build_past_feature_table(ws["cache_val"], index_rows, tmp_path / "past.parquet")
    df = pd.read_parquet(out)
    assert tuple(df.columns) == (*KEY_COLS, *PAST_FEATURE_COLS)
    assert len(df) == 1 and int(df["timestep"].iloc[0]) == 29 and (df["x_tc"] <= 35.0).all()

    # Reject t0-style tc < OBS_STEPS - 1
    with pytest.raises(ValueError, match="tc"):
        build_past_feature_table(ws["cache_val"], np.array([[0, OBS_STEPS - 2, 0]], dtype=np.int64), tmp_path / "bad.parquet")
