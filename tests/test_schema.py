import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import zipfile
import numpy as np
import pandas as pd
import pytest

from tsum.schema import (
    AV2_ATTRIBUTION,
    E2_FEATURE_COLS,
    ERROR_CASE_COLS,
    ERROR_TAXONOMY_COLS,
    EXCLUDE_COLS,
    HARDNEG_COLS,
    HZ,
    KEY_COLS,
    LABEL_COLS,
    LABEL_FRAMES,
    LANE_WIDTH,
    MEMBER_TO_TRACK,
    OBS_STEPS,
    PAST_FEATURE_COLS,
    PRED_COLS,
    PRED_STEPS,
    PROB_COLS,
    ROI_X_MAX,
    ROI_X_MIN,
    ROI_Y_ABS,
    STAY_FRAMES,
    T_CROSS_ALL_MIN,
    T_CROSS_MAIN_MAX,
    T_CROSS_MAIN_MIN,
    TRACK_OWNERSHIP,
    WEBAPP_BUNDLE_REQUIRED_KEYS,
    make_mock_workspace,
    roi_mask,
    validate_dataframe,
)


def test_agent_gates_require_identity_and_zero_pr_sync():
    root = Path(__file__).resolve().parents[1]
    agents_path = root / "AGENTS.md"
    claude_path = root / "CLAUDE.md"
    assert not agents_path.is_symlink() and not claude_path.is_symlink()
    agents = agents_path.read_text(encoding="utf-8")
    claude = claude_path.read_text(encoding="utf-8")
    assert agents.encode("utf-8") == claude.encode("utf-8")
    assert "현재 작업 중인 팀원이 누구인가요?" in agents
    assert "권세현 / 김영진 / 김태형 / 오준수 / 이제원" in agents
    assert "git pull --rebase origin main" in agents
    assert "check_ownership.py" in agents
    assert "김태형" in agents


def test_roi_mask_and_feature_contracts():
    assert (ROI_X_MIN, ROI_X_MAX, ROI_Y_ABS) == (0.0, 35.0, 8.0)
    assert (OBS_STEPS, PRED_STEPS, LABEL_FRAMES, STAY_FRAMES, HZ, LANE_WIDTH) == (20, 30, 25, 10, 10.0, 3.5)
    assert (T_CROSS_MAIN_MIN, T_CROSS_MAIN_MAX, T_CROSS_ALL_MIN) == (44, 99, 25)
    assert len(PAST_FEATURE_COLS) == 26
    assert len(E2_FEATURE_COLS) == 16
    assert LABEL_COLS == ("seq_id", "track_id", "event_type", "t_start_idx", "t_cross_idx", "t_end_idx", "side", "rule_version")
    assert HARDNEG_COLS == ("seq_id", "track_id", "t_cross_idx", "reason", "x_at_cross")
    assert EXCLUDE_COLS == ("seq_id", "track_id", "reason")
    assert PRED_COLS == ("seq_id", "track_id", "timestep", "alarm")
    assert PROB_COLS == ("seq_id", "track_id", "timestep", "prob", "alarm")
    assert KEY_COLS == ("seq_id", "track_id", "timestep")
    assert ERROR_TAXONOMY_COLS == ("category", "subset", "count", "share_pct")
    assert ERROR_CASE_COLS == ("case_type", "seq_id", "track_id", "t_cross_idx", "m3_alarm_count", "m6_max_prob", "note")
    assert WEBAPP_BUNDLE_REQUIRED_KEYS == ("meta", "scenarios")
    assert set(MEMBER_TO_TRACK) == {"권세현", "김영진", "김태형", "오준수", "이제원"}
    # Track 소유 경로가 서로 겹치지 않아야 한다
    seen = []
    for paths in TRACK_OWNERSHIP.values():
        seen.extend(paths)
    assert len(seen) == len(set(seen))
    x = np.array([0.0, 35.0, 35.1, -0.1, 15.0, 15.0, np.nan, np.inf])
    y = np.array([0.0, 8.0, 0.0, 0.0, 8.1, 2.0, 1.0, 1.0])
    v = np.array([True, True, True, True, True, False, True, True])
    assert roi_mask(x, y, v).tolist() == [True, True, False, False, False, False, False, False]


def test_ownership_guard_cli(tmp_path):
    root = Path(__file__).resolve().parents[1]
    guard = str(root / "scripts/check_ownership.py")
    ok = subprocess.run(
        [sys.executable, guard, "--member", "김영진", "--paths", "src/tsum/features/curvature.py", "tests/test_curvature.py"],
        capture_output=True, text=True,
    )
    assert ok.returncode == 0
    bad = subprocess.run(
        [sys.executable, guard, "--member", "김영진", "--paths", "src/tsum/models/m5_lgbm.py"],
        capture_output=True, text=True,
    )
    assert bad.returncode == 1
    assert "m5_lgbm.py" in (bad.stdout + bad.stderr)
    glob_ok = subprocess.run(
        [sys.executable, guard, "--member", "권세현", "--paths", "results/tables/error_taxonomy.csv"],
        capture_output=True, text=True,
    )
    assert glob_ok.returncode == 0
    dir_ok = subprocess.run(
        [sys.executable, guard, "--member", "이제원", "--paths", "results/figures/cases/sample.png"],
        capture_output=True, text=True,
    )
    assert dir_ok.returncode == 0
    unknown = subprocess.run(
        [sys.executable, guard, "--member", "홍길동", "--paths", "AGENTS.md"],
        capture_output=True, text=True,
    )
    assert unknown.returncode == 1

    # git status --porcelain 모드 및 rename 검사
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    (repo / ".gitignore").write_text((root / ".gitignore").read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "src/tsum/models").mkdir(parents=True)
    (repo / "src/tsum/models/m5_lgbm.py").write_text("# m5\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "src/tsum/models/m5_lgbm.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    # Track 4가 자기 파일 수정 + .gitignore 대상 파일 존재 -> 통과
    (repo / "src/tsum/models/m5_lgbm.py").write_text("# m5 updated\n", encoding="utf-8")
    (repo / "ignored.npy").write_text("x", encoding="utf-8")
    env = {"PYTHONPATH": str(root / "src"), "PATH": os.environ["PATH"]}
    git_ok = subprocess.run(
        [sys.executable, guard, "--member", "오준수"], cwd=repo, env=env, capture_output=True, text=True,
    )
    assert git_ok.returncode == 0, git_ok.stdout + git_ok.stderr
    # 타 트랙 파일로 rename 시 차단
    subprocess.run(["git", "mv", "src/tsum/models/m5_lgbm.py", "src/tsum/models/m4_rule.py"], cwd=repo, check=True)
    git_bad = subprocess.run(
        [sys.executable, guard, "--member", "오준수"], cwd=repo, env=env, capture_output=True, text=True,
    )
    assert git_bad.returncode == 1


def test_mock_workspace_and_attribution(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    expected_keys = {
        "cache_val", "cache_root", "av2_val", "sehyun_dir",
        "labels_train_dir", "val_labels_csv", "val_hardneg_csv",
        "cutin_seq_id", "hardneg_seq_id",
    }
    assert set(ws) == expected_keys
    assert (ws["cache_val"] / "rel_xy.npy").is_file()
    assert (ws["sehyun_dir"] / "rules.py").is_file()
    for seed in (0, 1, 2):
        ckpt = tmp_path / f"runs/e2-p25-s{seed}/checkpoints/best.ckpt"
        assert ckpt.is_file()
        assert zipfile.is_zipfile(ckpt)
        with zipfile.ZipFile(ckpt) as zf:
            assert {"archive/data.pkl", "archive/version", "archive/byteorder"}.issubset(zf.namelist())
            assert pickle.loads(zf.read("archive/data.pkl"))["arch"] == "TrajModel"
    assert "CC BY-NC-SA 4.0" in AV2_ATTRIBUTION
    for shard_name in ("train-0", "train-1", "train-2", "train-3", "val"):
        shard_dir = ws["cache_root"] / shard_name
        assert (shard_dir / "rel_xy.npy").is_file()
        assert (shard_dir / "ego_pose.npy").is_file()
        assert (shard_dir / "seq_ids.parquet").is_file()
        assert (shard_dir / "track_ids.parquet").is_file()
        assert (shard_dir / "meta.json").is_file()

    # sehyun_dir 호환 rules.alarm_from_prediction 및 metrics.py CLI 검증
    sys.path.insert(0, str(ws["sehyun_dir"]))
    try:
        import rules  # type: ignore

        past_cut = np.column_stack([np.full(20, 15.0), np.linspace(3.4, 2.2, 20)])
        fut_cut = np.column_stack([np.full(30, 15.0), np.linspace(2.1, 0.2, 30)])
        assert rules.alarm_from_prediction(past_cut, fut_cut) == 1
        fut_stay_out = np.column_stack([np.full(30, 15.0), np.full(30, -3.5)])
        assert rules.alarm_from_prediction(past_cut, fut_stay_out) == 0
    finally:
        sys.path.remove(str(ws["sehyun_dir"]))

    alarm_csv = tmp_path / "alarm.csv"
    pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 45, "alarm": 1},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 45, "alarm": 1},
    ]).to_csv(alarm_csv, index=False)
    score_dir = tmp_path / "score"
    res = subprocess.run(
        [
            sys.executable, str(ws["sehyun_dir"] / "metrics.py"),
            str(ws["val_labels_csv"]), str(alarm_csv), str(score_dir),
            "--hard-negatives", str(ws["val_hardneg_csv"]),
        ],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    metrics = json.loads((score_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["event"]["n_cut_in_events"] == 1
    assert metrics["event"]["n_true_alarm_episodes"] == 1
    assert metrics["hard_negatives"]["n_false_alarm_episodes_on_hard_negatives"] == 1

    with pytest.raises(ValueError, match="bad"):
        validate_dataframe(pd.DataFrame({"a": [1]}), ("seq_id",), "bad")
