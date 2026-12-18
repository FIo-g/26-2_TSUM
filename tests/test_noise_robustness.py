"""Offline checks for the fixed-index IPM experiment."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from tsum.eval.noise_metrics import EpisodeStudy, summarize_draws
from tsum.eval.noise_robustness import perturb, radial_median, require_keys, truth
from tsum.eval.operating_point import scenario_bootstrap_ci
from tsum.eval.pr_curve import compute_episode_pr_curve
from tsum.schema import KEY_COLS, make_mock_workspace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from noise_inference import windows
from noise_inputs import eligible


@pytest.mark.parametrize("rho", [0., .95])
def test_radial_calibration_and_correlation(rho):
    xy = np.zeros((2, 3600, 20, 2))
    xy[..., 0] = 27.5
    xy[1, ..., 0] = 32.5
    valid = np.ones(xy.shape[:-1], bool)
    error = perturb(xy, valid, 1., rho) - xy
    np.testing.assert_allclose(np.median(np.linalg.norm(error, axis=-1), axis=(1, 2)),
                               [.42, 1.03], rtol=.025)
    assert np.corrcoef(error[0, :, :-1, 0].ravel(), error[0, :, 1:, 0].ravel())[0, 1] == pytest.approx(rho, abs=.01)
    np.testing.assert_allclose(radial_median([27.5, 32.5]), [.42, 1.03])
    assert radial_median(99.) == radial_median(35.)


def test_mask_zero_chunking_prefix_and_scale():
    xy = np.ones((5, 4, 25, 2))
    valid = np.ones(xy.shape[:-1], bool)
    valid[..., :2] = False
    x = perturb(xy, valid, 1, .95)
    np.testing.assert_array_equal(x[~valid], xy[~valid])
    np.testing.assert_array_equal(perturb(xy, valid, 0, .95), xy)
    np.testing.assert_array_equal(perturb(xy[2:], valid[2:], 1, .95, 2), x[2:])
    np.testing.assert_allclose(perturb(xy, valid, 2, .95) - xy, 2 * (x - xy), atol=1e-15)
    xy[..., 21:, :] = 50
    np.testing.assert_array_equal(perturb(xy, valid, 1, .95)[..., :21, :], x[..., :21, :])
    with pytest.raises(ValueError):
        perturb(xy, valid, 1., 1.)


def test_observation_gate_and_stable_neighbors():
    xy = np.zeros((1, 6, 25, 2), np.float32)
    xy[0, :, :, 0] = np.array([11., 9., 10., 14., 42., 12.])[:, None]
    valid = np.ones(xy.shape[:-1], bool)
    valid[:, 5] = False
    valid[0, 3, :14] = False
    idx = np.array([[0, 19, 2], [0, 19, 3], [0, 19, 4]])
    seen, roi = eligible(xy, valid, idx)
    assert seen.tolist() == [True, False, True] and roi.tolist() == [True, False, False]
    obs, mask, lookup, pad = windows(xy, valid, idx[:1], 4, 30)
    assert obs[lookup[0, :4], -1, 0].tolist() == [10, 11, 9, 14]
    assert pad[0].tolist() == [False, False, False, False, True]
    xy[..., 20:, :] = -999.
    np.testing.assert_array_equal(windows(xy, valid, idx[:1], 4, 30)[0], obs)
    assert mask[lookup[0, 3]].sum() == 6


def test_episodes_and_paired_bootstrap_match_existing_scorer(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    pos, neg = ws["cutin_seq_id"], ws["hardneg_seq_id"]
    df = pd.DataFrame([(pos, "cutin_veh", 42, .7), (neg, "hn_veh", 41, .6),
                       (neg, "hn_veh", 40, .9), (pos, "cutin_veh", 40, .8),
                       (neg, "hn_veh", 43, .98), ("val_0002", "car", 39, .3)],
                      columns=[*KEY_COLS, "prob"])
    args = (ws["val_labels_csv"], [], ws["val_hardneg_csv"], ws["sehyun_dir"])
    study = EpisodeStudy(df[list(KEY_COLS)], args, {neg}, df.seq_id == neg, n_boot=100)
    alarm = df.prob.to_numpy() >= .5
    stats = summarize_draws(study.point(alarm))
    assert stats["recall"] == 1 and stats["precision"] == .5
    assert stats["curve_fp"] == stats["stationary_fp"] == stats["fp"] == 2
    a, *rest = args
    assert study.auc(df.prob)[0] == pytest.approx(compute_episode_pr_curve(a, df, *rest)[1])
    ci = scenario_bootstrap_ci(a, df.assign(alarm=alarm.astype(int)), *rest, n_boot=100)
    for name, field in [("recall", "event_recall"), ("precision", "event_precision"), ("fp", "false_alarms")]:
        np.testing.assert_allclose([stats[name+"_lo"], stats[name+"_hi"]], ci[field])
    assert study.point(np.zeros(len(df), bool))["recall"][0] == 0
    with pytest.raises(ValueError):
        require_keys(df, df.iloc[::-1])
    with pytest.raises(ValueError):
        truth("fit")


def test_postprocessor_preserves_order_resets_gaps_and_ignores_future():
    from run_noise_v4_gate import transform

    frame = pd.DataFrame([("a", "1", 20, 0.), ("a", "1", 19, 1.), ("a", "1", 22, .2),
                          ("a", "2", 20, .1), ("b", "1", 21, .4)],
                         columns=[*KEY_COLS, "prob"])
    for kind in ("asymmetric", "peak"):
        result = transform(frame, kind, 1., .5)
        np.testing.assert_allclose(result.prob, [.5, 1., .2, .1, .4])
        frame.loc[2, "prob"] = .8
        np.testing.assert_allclose(transform(frame, kind, 1., .5).prob[:2], result.prob[:2])
        frame.loc[2, "prob"] = .2


def test_gate_is_strict_and_checks_lead():
    from run_noise_v4_gate import choose

    record = dict(method="peak", dev_lead_mean=1.4, dev_pr_auc_env=.5, dev_curve_pr_auc_env=.4)
    late = dict(record, dev_lead_mean=1.2, dev_pr_auc_env=.8)
    assert choose([late], .5) == (None, False)
    assert choose([record, late], .5) == (record, False)
    assert choose([record, late], .499) == (record, True)


def test_rejected_or_modified_lock_cannot_start_val(monkeypatch, tmp_path):
    from hashlib import sha256
    import json
    import run_noise_v4_gate as gate

    baseline = {"models": {"m6b_v2": {"dev_pr_auc_env": .5}}}
    monkeypatch.setattr(gate, "v2_lock", lambda: baseline)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    lock = tmp_path / "lock.json"
    monkeypatch.setattr(gate, "LOCK", lock)
    record = dict(method="peak", dev_lead_mean=1.4, dev_pr_auc_env=.49, dev_curve_pr_auc_env=.4)
    lock.write_text(json.dumps(dict(grid_search=[record], promotion_passed=True, selected=record)))
    with pytest.raises(ValueError, match="hash"):
        gate.evaluate_once("bad digest")
    with pytest.raises(ValueError, match="gate closed"):
        gate.evaluate_once(sha256(lock.read_bytes()).hexdigest())
    assert not (tmp_path / "v4_val_started").exists()
    record["dev_pr_auc_env"] = .6
    lock.write_text(json.dumps(dict(grid_search=[record], promotion_passed=True, selected=record)))
    (tmp_path / "v4_val_started").touch()
    with pytest.raises(FileExistsError):
        gate.evaluate_once(sha256(lock.read_bytes()).hexdigest())


def test_noise_conditions_share_the_same_clean_reference():
    from noise_inference import CONDITIONS

    assert CONDITIONS["clean"][0] == 0
    assert set(CONDITIONS.values()) == {(0., 0.)} | {
        (scale, rho) for scale in (.5, 1., 2.) for rho in (0., .95)}
