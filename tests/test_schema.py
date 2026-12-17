import hashlib
import importlib.util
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
    assert subprocess.run(["git", "check-ignore", "-q", "bundle.json"], cwd=repo).returncode == 0
    assert subprocess.run(["git", "check-ignore", "-q", "webapp/bundle.json"], cwd=repo).returncode == 0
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


def _load_run_pipeline_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_pipeline", root / "scripts/run_pipeline.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_nvidia_smi(path: Path, body: str) -> str:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def test_check_gpu_idle_script(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/check_gpu_idle.sh"
    assert script.is_file() and os.access(script, os.X_OK)

    idle_bin = _make_fake_nvidia_smi(tmp_path / "smi_idle", "printf ' \\t\\r\\n '\n")
    idle_res = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "NVIDIA_SMI_BIN": idle_bin},
        capture_output=True, text=True,
    )
    assert idle_res.returncode == 0, idle_res.stderr

    busy_bin = _make_fake_nvidia_smi(
        tmp_path / "smi_busy",
        'if [[ "$*" == *"process_name"* ]]; then printf "12345, python, 4096 MiB\\n"; else printf "12345\\n67890\\n"; fi\n',
    )
    busy_res = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "NVIDIA_SMI_BIN": busy_bin},
        capture_output=True, text=True,
    )
    assert busy_res.returncode == 1
    assert "12345" in busy_res.stderr

    missing_res = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "NVIDIA_SMI_BIN": str(tmp_path / "no_such_nvidia_smi")},
        capture_output=True, text=True,
    )
    assert missing_res.returncode == 2

    fail_bin = _make_fake_nvidia_smi(tmp_path / "smi_fail", "exit 7\n")
    fail_res = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "NVIDIA_SMI_BIN": fail_bin},
        capture_output=True, text=True,
    )
    assert fail_res.returncode == 2


def test_pipeline_dry_run_order_and_val_freeze_lock_guard(tmp_path):
    root = Path(__file__).resolve().parents[1]
    runner = str(root / "scripts/run_pipeline.py")
    dry = subprocess.run(
        [sys.executable, runner, "--stage", "all", "--config", str(root / "configs/default.yaml"), "--dry-run"],
        capture_output=True, text=True,
    )
    assert dry.returncode == 0, dry.stderr
    order = [line.strip() for line in dry.stdout.splitlines() if line.startswith("STAGE:")]
    assert order == [
        "STAGE:labels", "STAGE:m4_past", "STAGE:e2_m6a",
        "STAGE:train_lgbm_dev", "STAGE:val_freeze", "STAGE:post_analysis",
    ]

    dry_tsum = tmp_path / "dry_tsum"
    single_dry = subprocess.run(
        [sys.executable, runner, "--stage", "e2_m6a", "--tsum-root", str(dry_tsum), "--dry-run"],
        capture_output=True, text=True,
    )
    assert single_dry.returncode == 0
    assert [line.strip() for line in single_dry.stdout.splitlines() if line.startswith("STAGE:")] == ["STAGE:e2_m6a"]
    assert not dry_tsum.exists()

    empty_tsum = tmp_path / "empty_tsum"
    blocked = subprocess.run(
        [sys.executable, runner, "--stage", "val_freeze", "--tsum-root", str(empty_tsum)],
        capture_output=True, text=True,
    )
    assert blocked.returncode != 0
    assert "dev_selection_lock.json" in (blocked.stdout + blocked.stderr)
    assert not empty_tsum.exists()

    eval_dir = tmp_path / "bad_lock_tsum" / "eval"
    eval_dir.mkdir(parents=True)
    lock_file = eval_dir / "dev_selection_lock.json"
    for bad_text in (
        "{broken json",
        json.dumps({"selected_m6": "m5", "target_high_recall": 0.85}),
        json.dumps({"selected_m6": "m6b", "target_high_recall": 0.75}),
    ):
        lock_file.write_text(bad_text, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, runner, "--stage", "val_freeze", "--tsum-root", str(eval_dir.parent)],
            capture_output=True, text=True,
        )
        assert res.returncode != 0
        assert not (eval_dir.parent / "runs").exists()

    lock_file.write_text(json.dumps({"selected_m6": "m6b", "target_high_recall": 0.86}), encoding="utf-8")
    (eval_dir / "val_freeze_summary.json").write_text(json.dumps({"selected_m6": "m6b"}), encoding="utf-8")
    for st in ("val_freeze", "all"):
        dup = subprocess.run(
            [sys.executable, runner, "--stage", st, "--tsum-root", str(eval_dir.parent)],
            capture_output=True, text=True,
        )
        assert dup.returncode != 0
        assert "val_freeze already executed" in (dup.stdout + dup.stderr)
        assert not (eval_dir.parent / "runs").exists()


def test_pipeline_guards_readonly_pbl_and_gpu_busy(tmp_path):
    root = Path(__file__).resolve().parents[1]
    runner = str(root / "scripts/run_pipeline.py")
    fake_home = tmp_path / "fake_home"
    (fake_home / "pbl_data").mkdir(parents=True)
    symlink_pbl = tmp_path / "link_pbl"
    symlink_pbl.symlink_to(fake_home / "pbl_data")

    env = {**os.environ, "HOME": str(fake_home)}
    for ro_target in (
        "~/pbl_data",
        "~/pbl_data/sub",
        "~/26-2_PBL",
        "~/venvs/bevtraj",
        str(symlink_pbl),
        str(root),
        str(fake_home),
    ):
        res = subprocess.run(
            [sys.executable, runner, "--stage", "labels", "--tsum-root", ro_target, "--dry-run"],
            env=env, capture_output=True, text=True,
        )
        assert res.returncode != 0, ro_target
        assert "Refusing protected" in (res.stdout + res.stderr), ro_target

    busy_bin = _make_fake_nvidia_smi(tmp_path / "smi_busy_gpu", "printf '9999\\n'\n")
    gpu_res = subprocess.run(
        [sys.executable, runner, "--stage", "e2_m6a", "--tsum-root", str(tmp_path / "tsum_gpu")],
        env={**env, "NVIDIA_SMI_BIN": busy_bin},
        capture_output=True, text=True,
    )
    assert gpu_res.returncode != 0
    assert "GPU idle check failed" in (gpu_res.stdout + gpu_res.stderr)


def test_pipeline_flock_manifest_and_fail_fast(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    rp = _load_run_pipeline_module()
    root = Path(__file__).resolve().parents[1]

    tsum_locked = tmp_path / "locked_tsum"
    (tsum_locked / "runs").mkdir(parents=True)
    with (tsum_locked / "runs" / ".pipeline.lock").open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        rc_locked = rp.main(["--stage", "labels", "--tsum-root", str(tsum_locked)])
        assert rc_locked != 0

    called: list[str] = []

    def ok_labels(ctx):
        called.append("labels")

    def boom_labels(ctx):
        called.append("labels_boom")
        raise RuntimeError("boom")

    def unexpected_m4(ctx):
        called.append("m4_past")

    tsum_ok = tmp_path / "ok_tsum"
    monkeypatch.setitem(rp.STAGE_HANDLERS, "labels", ok_labels)
    assert rp.main(["--stage", "labels", "--tsum-root", str(tsum_ok)]) == 0
    assert called == ["labels"]

    manifests = list((tsum_ok / "runs").glob("*/manifest.json"))
    assert len(manifests) == 1
    m_ok = json.loads(manifests[0].read_text(encoding="utf-8"))
    expected_sha = hashlib.sha256((root / "configs/default.yaml").read_bytes()).hexdigest()
    assert m_ok["status"] == "completed"
    assert m_ok["config_sha256"] == expected_sha
    assert m_ok["git_commit"]
    assert m_ok["timestamp_utc"] and m_ok["finished_utc"]
    assert m_ok["stages"][0]["name"] == "labels" and m_ok["stages"][0]["status"] == "completed"

    called.clear()
    monkeypatch.setitem(rp.STAGE_HANDLERS, "labels", boom_labels)
    monkeypatch.setitem(rp.STAGE_HANDLERS, "m4_past", unexpected_m4)
    assert rp.main(["--stage", "all", "--tsum-root", str(tsum_ok)]) != 0
    assert called == ["labels_boom"]
    latest_manifest = sorted((tsum_ok / "runs").glob("*/manifest.json"))[-1]
    m_fail = json.loads(latest_manifest.read_text(encoding="utf-8"))
    assert m_fail["status"] == "failed"
    assert "boom" in (m_fail["error"] or "")
    assert m_fail["stages"][0]["status"] == "failed"

    with pytest.raises(RuntimeError, match="tsum.nonexistent_mod"):
        rp._load_callable("tsum.nonexistent_mod", "fn")


def test_pipeline_boundary_helpers(tmp_path):
    rp = _load_run_pipeline_module()
    ws = make_mock_workspace(tmp_path, n_seqs=4)

    fit_seqs = tmp_path / "fit_seqs.txt"
    dev_seqs = tmp_path / "dev_seqs.txt"
    fit_seqs.write_text("0000_0000\n", encoding="utf-8")
    dev_seqs.write_text("3000_0000\n", encoding="utf-8")
    frag_dir = ws["labels_train_dir"] / "excludes"
    pd.DataFrame([("3000_0000", "frag_v", "track_fragment"), ("0000_0000", "frag_f", "track_fragment")],
                 columns=EXCLUDE_COLS).to_csv(frag_dir / "track_fragment_라벨분.csv", index=False)

    splits = rp._split_label_tables(ws["labels_train_dir"], fit_seqs, dev_seqs, tmp_path / "split_out")
    lbl_fit = pd.read_csv(splits["labels_fit"], dtype={"seq_id": str})
    lbl_dev = pd.read_csv(splits["labels_dev"], dtype={"seq_id": str})
    hn_fit = pd.read_csv(splits["hardneg_fit"], dtype={"seq_id": str})
    hn_dev = pd.read_csv(splits["hardneg_dev"], dtype={"seq_id": str})
    frag_dev = pd.read_csv(splits["dev_exclude_frag"], dtype={"seq_id": str})
    assert set(lbl_fit["seq_id"]) == {"0000_0000"}
    assert set(lbl_dev["seq_id"]) == {"3000_0000"}
    assert set(hn_fit["seq_id"]) == {"0000_0000"} and len(hn_dev) == 0
    assert set(frag_dev["seq_id"]) == {"3000_0000"}

    norm = rp._normalize_prob_df(pd.DataFrame({"seq_id": ["s1"], "track_id": ["t1"], "timestep": [20], "m6a_prob": [0.25]}))
    assert "prob" in norm.columns and norm["prob"].tolist() == [0.25]
    with pytest.raises(ValueError):
        rp._normalize_prob_df(pd.DataFrame({"prob": [1.2]}))
    with pytest.raises(ValueError):
        rp._normalize_prob_df(pd.DataFrame({"prob": [np.nan]}))

    e2_df = pd.DataFrame({
        "seq_id": ["s1", "s1"], "track_id": ["t1", "t2"], "timestep": [20, 21], "e2_feat": [1.0, 2.0],
    })
    past_df_shuffled = pd.DataFrame({
        "seq_id": ["s1", "s1"], "track_id": ["t2", "t1"], "timestep": [21, 20], "past_feat": [20.0, 10.0],
    })
    emb = np.arange(8, dtype=np.float16).reshape(2, 4)
    merged, emb_out = rp._merge_past_e2_preserve_emb(past_df_shuffled, e2_df, emb)
    assert merged["past_feat"].tolist() == [10.0, 20.0]
    assert emb_out is emb and emb_out.dtype == np.float16
    with pytest.raises(ValueError):
        rp._merge_past_e2_preserve_emb(past_df_shuffled, e2_df, emb.astype(np.float32))
    with pytest.raises(ValueError):
        rp._merge_past_e2_preserve_emb(past_df_shuffled, e2_df, emb[:1])

    ref_keys = pd.DataFrame({
        "seq_id": ["s1", "s1"], "track_id": ["t1", "far_t"], "timestep": [20, 20],
    })
    roi_pred = pd.DataFrame({
        "seq_id": ["s1"], "track_id": ["t1"], "timestep": [20], "prob": [0.85],
    })
    padded = rp._pad_predictions_to_eval_frames(roi_pred, ref_keys, prob_col="prob", threshold=0.5)
    assert padded["prob"].tolist() == [0.85, 0.0]
    assert padded["alarm"].tolist() == [1, 0]


def test_owner_integration_mode_and_path_traversal_block():
    root = Path(__file__).resolve().parents[1]
    guard = str(root / "scripts/check_ownership.py")
    ok = subprocess.run(
        [
            sys.executable, guard, "--member", "김태형", "--owner-integration",
            "--paths",
            "src/tsum/labels/extract.py",
            "src/tsum/models/m5_lgbm.py",
            "webapp/app.js",
            "docs/superpowers/plans/2026-12-13-tsum-pbl-integration-and-full-execution-plan.md",
            "docs/final-presentation-briefing.md",
        ],
        capture_output=True, text=True,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    non_owner = subprocess.run(
        [sys.executable, guard, "--member", "김영진", "--owner-integration", "--paths", "src/tsum/models/m5_lgbm.py"],
        capture_output=True, text=True,
    )
    assert non_owner.returncode == 1
    for bad_path in (
        "results/figures/cases/../../evil.py",
        "webapp/webapp_bundle.json",
        "webapp/custom_bundle.json",
        "results/figures/cases/demo.mp4",
    ):
        bad = subprocess.run(
            [sys.executable, guard, "--member", "김태형", "--owner-integration", "--paths", bad_path],
            capture_output=True, text=True,
        )
        assert bad.returncode == 1, bad_path


def test_v2_schema_constants_mock_velocities_and_lock_validator(tmp_path):
    from tsum.schema import (
        CURVE_DEG, CURVE_STEPS, KAPPA_ABS_MAX, LOCK_REQUIRED_KEYS,
        bev_obs_mask, validate_dev_selection_lock,
    )

    assert (CURVE_STEPS, CURVE_DEG, KAPPA_ABS_MAX) == (49, 5.0, 0.05)
    assert "platt_calibrators" in LOCK_REQUIRED_KEYS
    assert bev_obs_mask(np.array([[45.0, 14.0], [51.0, 0.0]]), np.array([True, True])).tolist() == [True, False]
    assert roi_mask(np.array([38.0]), np.array([0.0]), np.array([True]), x_max=40.0).tolist() == [True]

    ws = make_mock_workspace(tmp_path, n_seqs=2)
    pq = pd.read_parquet(ws["av2_val"] / ws["cutin_seq_id"] / f"scenario_{ws['cutin_seq_id']}.parquet")
    assert {"velocity_x", "velocity_y"}.issubset(pq.columns)
    assert np.isfinite(pq[["velocity_x", "velocity_y"]].to_numpy()).all()

    valid_lock = {
        "selected_m6": "m6b",
        "target_high_recall": 0.85,
        "dev_m3_recall": 0.84,
        "pr_auc_env": {"m5": 0.2, "m6a": 0.3, "m6b": 0.35},
        "thresholds": {
            "m5": {"op_high_recall": 0.2, "op_balanced": 0.5},
            "m6b": {"op_high_recall": 0.25, "op_balanced": 0.6},
        },
        "platt_calibrators": {"m5": {"a": 1.1, "b": -2.0}, "m6b": {"a": 1.3, "b": -2.5}},
    }
    assert validate_dev_selection_lock(valid_lock)["selected_m6"] == "m6b"
    bad_cal = {**valid_lock, "platt_calibrators": {"m6b": {"a": -0.5, "b": 0.0}}}
    with pytest.raises(ValueError, match="platt"):
        validate_dev_selection_lock(bad_cal)


def test_setup_script_uses_extra_index_url_and_gitignore_blocks_bundles():
    root = Path(__file__).resolve().parents[1]
    setup = (root / "scripts/setup_desktop_env.sh").read_text(encoding="utf-8")
    assert "--extra-index-url" in setup and "--index-url" not in setup
    gi = (root / ".gitignore").read_text(encoding="utf-8")
    assert "*_bundle.json" in gi and "*.mp4" in gi


def test_val_eval_keys_t0_conversion_and_no_m3_roi_fallback(tmp_path):
    rp = _load_run_pipeline_module()
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    alarm_dir = tmp_path / "alarm_val"
    alarm_dir.mkdir()
    np.save(alarm_dir / "index.npy", np.array([[0, 5, 0], [0, 10, 0]], dtype=np.int32))
    paths = {"cache_root": ws["cache_root"], "val_alarm_dir": alarm_dir}
    keys = rp._build_val_eval_keys(paths)
    assert keys["timestep"].tolist() == [24, 29]

    with pytest.raises(FileNotFoundError):
        rp._build_val_eval_keys({"cache_root": ws["cache_root"], "val_alarm_dir": tmp_path / "missing"})

    m4_dir = tmp_path / "tsum" / "eval" / "val" / "m4"
    m4_dir.mkdir(parents=True)
    (m4_dir / "alarm_m3_roi_s0.csv").write_text("seq_id,track_id,timestep,alarm\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        rp._resolve_canonical_m3_csv(m4_dir, tmp_path / "empty_pbl_score")


def test_pipeline_mock_e2e_all_stages_and_lock_enforcement(tmp_path, monkeypatch):
    from tsum.features import e2_features as e2_mod
    from tsum.schema import _cutin_y, _write_av2_scenario, validate_dev_selection_lock

    rp = _load_run_pipeline_module()
    pbl_root = tmp_path / "pbl_mock"
    ws = make_mock_workspace(pbl_root, n_seqs=4)

    # Ensure train-1 row 0 also has a cut-in so 2-fold StratifiedGroupKFold has positives in every fold.
    t1_dir = ws["cache_root"] / "train-1"
    t1_rel = np.load(t1_dir / "rel_xy.npy").copy()
    t1_val = np.load(t1_dir / "valid.npy").copy()
    t1_rel[0, 0, :, 0] = 15.0
    t1_rel[0, 0, :, 1] = _cutin_y(t1_rel.shape[2], t_cross=55)
    t1_val[0, 0, :] = True
    np.save(t1_dir / "rel_xy.npy", t1_rel)
    np.save(t1_dir / "valid.npy", t1_val)

    # Populate av2/mf/train scenarios matching cache/train-0..3 so extract_split_labels runs for real.
    av2_train = ws["av2_val"].parent / "train"
    for shard_name in ("train-0", "train-1", "train-2", "train-3"):
        sdir = ws["cache_root"] / shard_name
        rel_xy = np.load(sdir / "rel_xy.npy")
        valid = np.load(sdir / "valid.npy")
        agent_meta = np.load(sdir / "agent_meta.npy")
        ego_pose = np.load(sdir / "ego_pose.npy")
        seq_df = pd.read_parquet(sdir / "seq_ids.parquet")
        trk_df = pd.read_parquet(sdir / "track_ids.parquet")
        for r_idx, sid in zip(seq_df["row"], seq_df["seq_id"]):
            row_tracks = [
                (int(sl), str(tid))
                for sl, tid in zip(
                    trk_df.loc[trk_df["row"] == r_idx, "slot"],
                    trk_df.loc[trk_df["row"] == r_idx, "track_id"],
                )
            ]
            _write_av2_scenario(av2_train, str(sid), rel_xy[r_idx], valid[r_idx], agent_meta[r_idx], ego_pose[r_idx], row_tracks)

    # Create PBL-format alarm_val_dir/{index.npy, pred_e2-p25-s0.npy} for val.
    alarm_val_dir = pbl_root / "runs" / "a1-e2-alarm-val" / "alarm" / "val"
    alarm_val_dir.mkdir(parents=True, exist_ok=True)
    v_rel = np.load(ws["cache_val"] / "rel_xy.npy")
    v_val = np.load(ws["cache_val"] / "valid.npy")
    v_meta = np.load(ws["cache_val"] / "agent_meta.npy")
    idx_rows = []
    for r in range(v_rel.shape[0]):
        for s in range(v_rel.shape[1]):
            if v_meta[r, s, 0] not in (0, 4) or v_meta[r, s, 1] == 0:
                continue
            for t0 in range(0, v_rel.shape[2] - OBS_STEPS + 1):
                if v_val[r, s, t0 + OBS_STEPS - 1] and int(v_val[r, s, t0 : t0 + OBS_STEPS].sum()) >= 10:
                    idx_rows.append((r, t0, s))
    idx_arr = np.asarray(idx_rows, dtype=np.int32)
    np.save(alarm_val_dir / "index.npy", idx_arr)
    fut_arr = np.zeros((len(idx_arr), PRED_STEPS, 2), dtype=np.float32)
    for k, (r, t0, s) in enumerate(idx_arr):
        tc = t0 + OBS_STEPS - 1
        steps = np.minimum(tc + 1 + np.arange(PRED_STEPS), v_rel.shape[2] - 1)
        fut_arr[k] = v_rel[r, s, steps]
    np.save(alarm_val_dir / "pred_e2-p25-s0.npy", fut_arr)

    def _fake_extract_e2(cfg, shard_name, roi_index, out_dir, device="cuda", *, dev_m3_out_dir=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sdir = Path(cfg["pbl"]["cache_dir"]) / shard_name
        rel_xy = np.load(sdir / "rel_xy.npy", mmap_mode="r")
        seq_df = pd.read_parquet(sdir / "seq_ids.parquet")
        trk_df = pd.read_parquet(sdir / "track_ids.parquet")
        seq_map = dict(zip(seq_df["row"].astype(int), seq_df["seq_id"].astype(str)))
        trk_map = {(int(r), int(s)): str(t) for r, s, t in zip(trk_df["row"], trk_df["slot"], trk_df["track_id"])}

        n = len(roi_index)
        r_a, tc_a, s_a = roi_index[:, 0], roi_index[:, 1], roi_index[:, 2]
        y_tc = np.abs(rel_xy[r_a, s_a, tc_a, 1].astype(np.float32))
        y_fut = np.abs(rel_xy[r_a, s_a, np.minimum(tc_a + 15, rel_xy.shape[2] - 1), 1].astype(np.float32))
        data = {
            "seq_id": [seq_map[int(r)] for r in r_a],
            "track_id": [trk_map[(int(r), int(s))] for r, s in zip(r_a, s_a)],
            "timestep": tc_a.astype(np.int64),
        }
        for j, col in enumerate(E2_FEATURE_COLS):
            data[col] = (y_fut if j % 2 == 0 else (y_tc - y_fut)).astype(np.float32)
        pq = out_dir / f"features_e2_{shard_name}.parquet"
        pd.DataFrame(data).to_parquet(pq, index=False)

        emb = np.zeros((n, 16), dtype=np.float16)
        emb[:, 0] = (y_tc - y_fut).astype(np.float16)
        emb[:, 1] = y_fut.astype(np.float16)
        emb_p = out_dir / f"emb_e2_{shard_name}.npy"
        np.save(emb_p, emb)

        if dev_m3_out_dir is not None:
            dev_dir = Path(dev_m3_out_dir)
            dev_dir.mkdir(parents=True, exist_ok=True)
            alarm = (y_fut < 1.75).astype(np.int8)
            pd.DataFrame(
                {"seq_id": data["seq_id"], "track_id": data["track_id"], "timestep": data["timestep"], "alarm": alarm}
            ).to_csv(dev_dir / "alarm_m3_dev_s0.csv", index=False)
        return pq, emb_p

    monkeypatch.setattr(e2_mod, "extract_e2_features_and_embeddings", _fake_extract_e2)
    monkeypatch.setattr(rp, "_check_gpu_idle", lambda: None)

    tsum_root = tmp_path / "tsum_out"
    repo_results = tmp_path / "repo_results"
    cfg_path = tmp_path / "cfg.yaml"
    pbl_repo = tmp_path / "pbl_repo"
    pbl_repo.mkdir()
    cfg_path.write_text(
        f"pbl:\n"
        f"  repo_dir: {pbl_repo}\n"
        f"  data_root: {pbl_root}\n"
        f"  sehyun_dir: {ws['sehyun_dir']}\n"
        f"  cache_dir: {ws['cache_root']}\n"
        f"  av2_dir: {ws['av2_val'].parent}\n"
        f"  alarm_val_dir: {alarm_val_dir}\n"
        f"  e2_ckpts: []\n"
        f"tsum_data_root: {tsum_root}\n"
        f"roi: {{x_min: 0.0, x_max: 35.0, y_abs: 8.0}}\n"
        f"split: {{fit_prefixes: ['0', '1', '2'], dev_prefixes: ['3'], val_split: val}}\n"
        f"eval: {{seeds: [0], n_folds: 2, neg_ratio: 2}}\n",
        encoding="utf-8",
    )

    rc = rp.main([
        "--stage", "all",
        "--config", str(cfg_path),
        "--tsum-root", str(tsum_root),
        "--results-dir", str(repo_results),
        "--device", "cpu",
    ])
    assert rc == 0

    lock = json.loads((tsum_root / "eval" / "dev_selection_lock.json").read_text(encoding="utf-8"))
    assert validate_dev_selection_lock(lock)["selected_m6"] in {"m6a", "m6b"}
    assert "m6b_no_oof" in lock["thresholds"]

    summary = pd.read_csv(tsum_root / "eval" / "val" / "val_eval_summary.csv")
    assert {"main", "straight", "curve", "le20m", "tcross_25_43"}.issubset(set(summary["subset"]))
    assert {"M1", "M2", "M3", "M3+ROI", "M4", "M4+ROI", "Oracle", "Oracle+y_curv"}.issubset(set(summary["model"]))
    assert (repo_results / "tables" / "model_comparison.csv").is_file()
    assert (repo_results / "tables" / "error_taxonomy.csv").is_file()
    assert (repo_results / "figures" / "pr_curves.png").is_file()

    bundle = json.loads((tsum_root / "webapp_bundle" / "webapp_bundle.json").read_text(encoding="utf-8"))
    assert "thresholds" in bundle["meta"]["models_info"]["M6"]
    assert set(bundle["meta"]["models_info"]["M6"]["thresholds"]) == {"high_recall", "balanced"}


def test_past_v2_cols_lock_v2_and_tar_forbidden():
    from tsum.schema import (
        PAST_FEATURE_COLS,
        PAST_V2_EXTRA_COLS,
        PAST_V2_FEATURE_COLS,
        validate_dev_selection_lock_v2,
    )

    assert len(PAST_V2_EXTRA_COLS) == 17
    assert len(PAST_V2_FEATURE_COLS) == len(PAST_FEATURE_COLS) + 17 == 43
    assert set(PAST_V2_EXTRA_COLS).isdisjoint(set(PAST_FEATURE_COLS))

    valid_lock = {
        "target_high_recall": 0.8136,
        "dev_m3_recall": 0.8136,
        "v1_m6_dev_pr_auc": 0.4277,
        "promotion_passed": True,
        "models": {
            "m5_v2": {
                "regime": "A",
                "num_leaves": 31,
                "ema_alpha": 1.0,
                "dev_pr_auc_env": 0.41,
                "dev_curve_pr_auc_env": 0.12,
                "dev_lead_mean": 1.45,
                "thresholds": {"op_high_recall": 0.7, "op_balanced": 0.9},
                "platt_calibrator": {"a": 1.0, "b": -2.0},
            },
            "m6b_v2": {
                "regime": "B",
                "num_leaves": 31,
                "ema_alpha": 0.6,
                "dev_pr_auc_env": 0.45,
                "dev_curve_pr_auc_env": 0.15,
                "dev_lead_mean": 1.50,
                "thresholds": {"op_high_recall": 0.65, "op_balanced": 0.92},
                "platt_calibrator": {"a": 0.9, "b": -2.5},
            },
            "m6b_v2_no_oof": {
                "regime": "A",
                "num_leaves": 31,
                "ema_alpha": 1.0,
                "dev_pr_auc_env": 0.43,
                "dev_curve_pr_auc_env": 0.13,
                "dev_lead_mean": 1.48,
                "thresholds": {"op_high_recall": 0.7, "op_balanced": 0.91},
                "platt_calibrator": {"a": 0.95, "b": -2.2},
            },
        },
    }
    assert validate_dev_selection_lock_v2(valid_lock)["promotion_passed"] is True

    root = Path(__file__).resolve().parents[1]
    assert (root / "AGENTS.md").read_bytes() == (root / "CLAUDE.md").read_bytes()
    res = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/check_ownership.py"),
            "--member",
            "김태형",
            "--owner-integration",
            "--paths",
            "saved_models/simpl_av2_bezier_ckpt-fix.tar",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0


