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
    assert agents_path.read_bytes() == claude_path.read_bytes()
    agents = agents_path.read_text(encoding="utf-8")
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
    glob_sub_bad = subprocess.run(
        [sys.executable, guard, "--member", "권세현", "--paths", "results/tables/error_archive/junk.csv"],
        capture_output=True, text=True,
    )
    assert glob_sub_bad.returncode == 1
    dir_ok = subprocess.run(
        [sys.executable, guard, "--member", "이제원", "--paths", "results/figures/cases/sample.png", "results/figures/cases/labels/plot.png"],
        capture_output=True, text=True,
    )
    assert dir_ok.returncode == 0
    for forbidden in (
        "results/figures/cases/cache.npy",
        "results/figures/cases/weights.txt",
        "results/figures/cases/data/frame.png",
        "labels/train.csv",
        "results/figures/cases/junk.csv",
    ):
        forb_res = subprocess.run(
            [sys.executable, guard, "--member", "이제원", "--paths", forbidden],
            capture_output=True, text=True,
        )
        assert forb_res.returncode == 1, forbidden
    unknown = subprocess.run(
        [sys.executable, guard, "--member", "홍길동", "--paths", "AGENTS.md"],
        capture_output=True, text=True,
    )
    assert unknown.returncode == 1

    # git status -z --no-renames 모드, 공백 보존, " -> " 포함 파일명, .gitignore 검증
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    (repo / ".gitignore").write_text((root / ".gitignore").read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "AGENTS.md").write_text("# agents\n", encoding="utf-8")
    (repo / "src/tsum/models").mkdir(parents=True)
    (repo / "src/tsum/models/m5_lgbm.py").write_text("# m5\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "AGENTS.md", "src/tsum/models/m5_lgbm.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    # .gitignore: /labels/* 차단, src/tsum/labels/extract.py 및 results/tables/*.csv 추적 허용
    assert subprocess.run(["git", "check-ignore", "-q", "labels/train_labels_v0.3.1.csv"], cwd=repo).returncode == 0
    assert subprocess.run(["git", "check-ignore", "-q", "src/tsum/labels/extract.py"], cwd=repo).returncode == 1
    assert subprocess.run(["git", "check-ignore", "-q", "results/tables/error_summary.csv"], cwd=repo).returncode == 1

    env = {"PYTHONPATH": str(root / "src"), "PATH": os.environ["PATH"]}
    (repo / "src/tsum/models/m5_lgbm.py").write_text("# m5 updated\n", encoding="utf-8")
    (repo / "ignored.npy").write_text("x", encoding="utf-8")
    assert subprocess.run([sys.executable, guard, "--member", "오준수"], cwd=repo, env=env, capture_output=True).returncode == 0
    subprocess.run(["git", "mv", "src/tsum/models/m5_lgbm.py", "src/tsum/models/m4_rule.py"], cwd=repo, check=True)
    assert subprocess.run([sys.executable, guard, "--member", "오준수"], cwd=repo, env=env, capture_output=True).returncode == 1
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=repo, check=True, capture_output=True)

    # 후행 공백 포함 파일명("AGENTS.md ")은 거부되고 "AGENTS.md" 수정만 허용되어야 한다
    (repo / "AGENTS.md ").write_text("# rogue\n", encoding="utf-8")
    space_bad = subprocess.run([sys.executable, guard, "--member", "김태형"], cwd=repo, env=env, capture_output=True, text=True)
    assert space_bad.returncode == 1
    (repo / "AGENTS.md ").unlink()
    (repo / "AGENTS.md").write_text("# updated\n", encoding="utf-8")
    assert subprocess.run([sys.executable, guard, "--member", "김태형"], cwd=repo, env=env, capture_output=True).returncode == 0
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=repo, check=True, capture_output=True)

    # " -> " 포함 파일명도 Track 1 소유 글롭으로 정상 통과해야 한다
    (repo / "results/tables").mkdir(parents=True)
    (repo / "results/tables/error_a -> b.csv").write_text("x\n", encoding="utf-8")
    arrow_ok = subprocess.run([sys.executable, guard, "--member", "권세현"], cwd=repo, env=env, capture_output=True, text=True)
    assert arrow_ok.returncode == 0, arrow_ok.stdout + arrow_ok.stderr

    # setup_desktop_env.sh 읽기 전용 경로 보호 가드 검증 (격리된 fake_home + 리터럴 ~ 포함)
    setup_sh = str(root / "scripts/setup_desktop_env.sh")
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    for ro_target in ("~/venvs/bevtraj", "~/26-2_PBL/venv", "~/pbl_data/sub"):
        ro_env = {"PATH": os.environ["PATH"], "HOME": str(fake_home), "PYTHON_BIN": sys.executable, "TSUM_VENV": ro_target}
        blocked = subprocess.run(["bash", setup_sh], cwd=tmp_path, env=ro_env, capture_output=True, text=True)
        assert blocked.returncode == 1
        assert "Refusing protected read-only path" in blocked.stderr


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
            meta = pickle.loads(zf.read("archive/data.pkl"))
            assert meta["arch"] == "TrajModel" and "pytorch-lightning_version" in meta
    assert "CC BY-NC-SA 4.0" in AV2_ATTRIBUTION
    for shard_name in ("train-0", "train-1", "train-2", "train-3", "val"):
        shard_dir = ws["cache_root"] / shard_name
        for fn in ("rel_xy.npy", "ego_pose.npy", "seq_ids.parquet", "track_ids.parquet", "meta.json"):
            assert (shard_dir / fn).is_file()

    val_lbl = pd.read_csv(ws["val_labels_csv"])
    assert (val_lbl["t_end_idx"] == val_lbl["t_cross_idx"]).all()
    train_lbl = pd.read_csv(ws["labels_train_dir"] / "labels_v0.3.1.csv")
    assert (train_lbl["t_end_idx"] == train_lbl["t_cross_idx"]).all()

    # sehyun_dir 실제 API 및 val_0000 + val_0001 추출 일치 검증
    sehyun_mods = ("common", "av2_lanes", "rules", "baseline", "metrics")
    sys.path.insert(0, str(ws["sehyun_dir"]))
    try:
        import av2_lanes  # type: ignore
        import baseline  # type: ignore
        import metrics  # type: ignore
        import rules  # type: ignore

        found_cutin = set()
        found_hn = set()
        for sid in (ws["cutin_seq_id"], ws["hardneg_seq_id"]):
            df = pd.read_parquet(ws["av2_val"] / sid / f"scenario_{sid}.parquet")
            av = df[df["track_id"] == "AV"].sort_values("timestep")
            ego_xy = av[["position_x", "position_y"]].to_numpy()
            ego_h = av["heading"].to_numpy()
            lm = av2_lanes.LaneMap(ws["av2_val"] / sid / f"log_map_archive_{sid}.json")
            sids = lm.ego_segments(ego_xy, ego_h)
            line, hl, hr, inter = lm.corridor(sids[0], set(sids))
            _, _, _, _, s_probe = av2_lanes.project(np.array([[10.0, 2.0], [10.0, -2.0]]), line, hl, hr, inter)
            assert np.allclose(s_probe, [2.0, -2.0])
            for tid, sub in df[df["track_id"] != "AV"].groupby("track_id"):
                sub = sub.sort_values("timestep")
                pts = sub[["position_x", "position_y"]].to_numpy()
                x_rel = pts[:, 0] - ego_xy[:, 0]
                d, w, _, _, _ = av2_lanes.project(pts, line, hl, hr, inter)
                events, rejected = rules.label_track(x_rel, d, w)
                for ev_type, t_cross, _ in events:
                    found_cutin.add((sid, tid, ev_type, int(t_cross)))
                for t_cross, reason in rejected:
                    if reason == "crossed_through":
                        found_hn.add((sid, tid, int(t_cross), "crossing", float(x_rel[t_cross])))

        exp_lbl = {(r.seq_id, r.track_id, r.event_type, int(r.t_cross_idx)) for r in val_lbl.itertuples(index=False)}
        val_hn = pd.read_csv(ws["val_hardneg_csv"])
        exp_hn = {(r.seq_id, r.track_id, int(r.t_cross_idx), r.reason, float(r.x_at_cross)) for r in val_hn.itertuples(index=False)}
        assert found_cutin == exp_lbl
        assert found_hn == exp_hn

        past_cut = np.column_stack([np.full(20, 15.0), np.linspace(3.4, 2.2, 20)])
        fut_cut = np.column_stack([np.full(30, 15.0), np.linspace(2.1, 0.2, 30)])
        assert rules.alarm_from_prediction(past_cut, fut_cut) == 1
        past_cross = np.column_stack([np.full(20, 15.0), np.linspace(-2.4, -1.8, 20)])
        fut_cross = np.column_stack([np.full(30, 15.0), np.concatenate([np.linspace(-1.4, 2.4, 10), np.full(20, 2.4)])])
        assert rules.alarm_from_prediction(past_cross, fut_cross) == 0

        assert baseline.MIN_V_LAT == 0.2
        assert baseline.judge(15.0, 2.5, 1.0)[0] == 1

        # metrics.evaluate: dict-row 입력 강제, 2-tuple 반환, 무경고 precision is None, hardneg 구간 검사
        lbl_dicts = [{"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "event_type": "cut_in", "t_start_idx": 30, "t_cross_idx": 55}]
        hn_dicts = [{"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "t_cross_idx": 55, "reason": "crossing"}]
        empty_sum, empty_evs = metrics.evaluate(
            lbl_dicts, [{"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 45, "alarm": 0}], hardneg_rows=hn_dicts
        )
        assert empty_sum["event"]["precision"] is None and empty_sum["event"]["n_detected"] == 0 and len(empty_evs) == 1
        in_sum, _ = metrics.evaluate(
            lbl_dicts, [{"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 45, "alarm": 1}], hardneg_rows=hn_dicts
        )
        out_sum, _ = metrics.evaluate(
            lbl_dicts, [{"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 20, "alarm": 1}], hardneg_rows=hn_dicts
        )
        assert in_sum["hard_negatives"]["n_false_alarm_episodes_on_hard_negatives"] == 1
        assert out_sum["hard_negatives"]["n_false_alarm_episodes_on_hard_negatives"] == 0
        with pytest.raises((AttributeError, TypeError)):
            metrics.evaluate([(ws["cutin_seq_id"], "cutin_veh", "cut_in", 30, 55)], [{"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 45, "alarm": 0}])
    finally:
        sys.path.remove(str(ws["sehyun_dir"]))
        for mod in sehyun_mods:
            sys.modules.pop(mod, None)

    alarm_csv = tmp_path / "alarm.csv"
    pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 45, "alarm": 1},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 45, "alarm": 1},
    ]).to_csv(alarm_csv, index=False)

    # 2-arg CLI (out_dir 생략) stdout 요약 출력 검증
    cli_two = subprocess.run(
        [sys.executable, str(ws["sehyun_dir"] / "metrics.py"), str(ws["val_labels_csv"]), str(alarm_csv)],
        capture_output=True, text=True,
    )
    assert cli_two.returncode == 0 and "[frame]" in cli_two.stdout and "[event]" in cli_two.stdout and "[lead_time_s]" in cli_two.stdout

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
    metrics_json = json.loads((score_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["event"]["n_cut_in_events"] == 1
    assert metrics_json["event"]["n_detected"] == 1
    assert metrics_json["event"]["n_true_alarm_episodes"] == 1
    assert metrics_json["hard_negatives"]["n_false_alarm_episodes_on_hard_negatives"] == 1
    assert (score_dir / "events.csv").is_file()

    with pytest.raises(ValueError, match="bad"):
        validate_dataframe(pd.DataFrame({"a": [1]}), ("seq_id",), "bad")
