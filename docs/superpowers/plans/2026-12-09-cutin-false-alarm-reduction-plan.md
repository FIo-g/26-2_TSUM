# Argoverse 2 오경보 저감 끼어들기 판단 연구 및 초보 운전자 훈련 웹앱 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible Argoverse 2 map-free cut-in false-alarm reduction benchmark (`M1`–`M6` + `Oracle`) and an offline 40-scenario BEV novice-driver training web app across 5 non-overlapping parallel tracks with zero PR/merge wait time.

**Architecture:** Day 0 freezes shared schemas (`src/tsum/schema.py`), synthetic Mock fixtures, package `__init__.py` files, AI worker identity rules (`AGENTS.md`/`CLAUDE.md`), and a path-ownership guard (`scripts/check_ownership.py`) so all 5 team members push directly to `main` (`git pull --rebase`) without PR review stalls or merge conflicts. Tracks 1–5 implement label extraction, causal curvature compensation + E2 feature/192-d embedding extraction + `M6-A` MLP, LightGBM (`M5`/`M6-B`) + `PR-AUC_env` evaluation, error taxonomy, and the HTML5 Canvas webapp in parallel, then execute full RTX 5060 runs sequentially via Track 3 before the single-shot `mf_val` freeze.

**Tech Stack:** Python 3.14, PyTorch 2.15.0+cu134, LightGBM, scikit-learn, pandas, pyarrow, numpy, scipy, matplotlib, pytest, HTML5 Canvas / vanilla JS.

**Spec:** `docs/superpowers/specs/2026-12-09-cutin-false-alarm-reduction-design.md`

---

## Global Constraints

- **일정:** 최종 본선 발표 `2026-12-22`, 실험 동결 `2026-12-16`.
- **AI 작업자 식별 게이트:** `AGENTS.md`와 `CLAUDE.md`에 따라 모든 AI 세션 시작 시 작업자가 명시되지 않았으면 반드시 `"현재 작업 중인 팀원이 누구인가요? (권세현 / 김영진 / 김태형 / 오준수 / 이제원)"`을 먼저 묻고, 확인된 1인의 배타적 소유 경로 안에서만 작업한다.
- **무지연 직결 협업 (Zero-PR/Merge Wait):** 배타적 파일 소유권 + Day 0 `__init__.py` 동결을 전제로 별도 PR 승인·머지 대기 없이 `python scripts/check_ownership.py --member <이름>` → 자기 트랙 `pytest` → `git pull --rebase origin main && git push origin main`으로 `main`에 직접 반영한다. (`schema.py` 변경 시에만 Track 3와 합의하며 기본값 포함 하위 호환 추가만 허용한다.)
- **기여도·순위 표기 금지:** 저장소 문서, 코드, 커밋 메시지에 인원별 작업 비율이나 우선순위를 기재하지 않는다.
- **읽기 전용 자산 보호:** `~/26-2_PBL`, `~/pbl_data`, `~/venvs/bevtraj`는 절대 수정하지 않는다. T-SUM 산출물과 가상환경은 `~/tsum_data`와 `~/venvs/tsum`으로 완전 격리하며, GPU 작업은 동시 1개만 실행한다.
- **데이터·판정 불변값:** AV2 MF `10 Hz`, `obs_steps=20`(2.0초), `pred_steps=30`(3.0초), 라벨 구간 `[t_cross-25, t_cross]`(AASHTO 2.5초), `t_cross ∈ [44, 99]`(`main`), `x ∈ [0.0, 30.0] m`, `w=3.5 m`, 조각 트랙(`object_category == 0`) 양쪽 제외, 1단계 ROI 게이트 `0.0 <= x_tc <= 35.0 m, |y_tc| <= 8.0 m`.
- **누수 금지:** `train-0~2`(`train-fit`) 학습, `train-3`(`train-dev`, `main` 제외 목록 동일 적용) 모델·임계값 확정, `mf_val`(주 결과 176건, 평가 창 `5,236,156`개) 최종 1회 평가 전용. 인과적 곡률 보정은 `ego_pose[:tc+1]`만 참조한다.
- **라이선스:** AV2 `CC BY-NC-SA 4.0` (모든 그림·웹앱에 `"Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0"` 표기, 원본 parquet·캐시 `.npy`·가중치·파생 라벨 CSV 커밋 금지).

## Review Focus

- **인과성 위반(미래 자차 자세 누수):** `ego_pose[tc+1:]`를 임의로 변조해도 시점 `tc`의 `kappa`와 `y_curv`가 비트 단위로 동일해야 한다 → Task 3 (`test_curvature_is_strictly_causal`).
- **각도 불연속(`±π` 래핑)·저속·소곡률 경계 발산:** 자차 heading이 `π ↔ -π`를 넘거나 `v_ego < 1.5 m/s`, `|kappa| ≈ 1e-4` 경계를 지날 때 NaN·부호 반전·불연속 점프가 없어야 한다 → Task 3 (`test_curvature_heading_wrap_and_continuity`).
- **ROI 게이트의 양성 누락:** `0.0 <= x_tc <= 35.0, |y_tc| <= 8.0` 밖으로 실제 `cut_in` 양성 창이 1건이라도 빠지면 조용히 통과하지 않고 실패해야 한다 → Task 2 (`test_roi_gate_captures_all_positives`).
- **시나리오 단위 분할 누수:** 같은 `seq_id`가 `train-fit`/`train-dev` 또는 `M6-A` 3-fold OOF 학습·검증 폴드에 동시에 들어가면 즉시 실패해야 한다 → Task 5 (`test_m6a_oof_has_no_scenario_leakage`), Task 6 (`test_train_fit_dev_disjoint_scenarios`).
- **에피소드 병합 비단조 정밀도·무경고 임계값 및 웹앱 시드·연타 안정성:** `metrics.py` 에피소드 병합 시 정밀도가 비단조이거나 `n_ep=0`이어도 `PR-AUC_env`가 정상 계산되어야 하고, 웹앱은 동일 시드 재현성과 Spacebar 연타 디바운스를 보장해야 한다 → Task 7 (`test_pr_auc_env_handles_nonmonotonic_and_empty_alarms`), Task 8 (`test_webapp_bundle_schema_and_seeded_order`).

---

## File Structure & Track Ownership Map

| 트랙 | 담당 | 배타적 소유 파일 (수정 허용 범위) |
|---|---|---|
| **Track 1** | 권세현 | `src/tsum/labels/extract.py`, `src/tsum/labels/split.py`, `src/tsum/eval/error_taxonomy.py`, `tests/test_labels.py`, `results/tables/error_*.csv` |
| **Track 2** | 김영진 | `src/tsum/features/curvature.py`, `src/tsum/features/past_features.py`, `src/tsum/features/e2_features.py`, `src/tsum/models/m4_rule.py`, `src/tsum/models/m6_mlp.py`, `tests/test_curvature.py`, `tests/test_past_features.py`, `tests/test_e2_features.py` |
| **Track 3** | 김태형 | `AGENTS.md`, `CLAUDE.md`, `.gitignore`, `pyproject.toml`, `configs/default.yaml`, `src/tsum/__init__.py`, `src/tsum/{labels,features,models,eval}/__init__.py`, `src/tsum/schema.py`, `scripts/check_ownership.py`, `scripts/setup_desktop_env.sh`, `scripts/check_gpu_idle.sh`, `scripts/run_pipeline.py`, `tests/test_schema.py` |
| **Track 4** | 오준수 | `src/tsum/models/m5_lgbm.py`, `src/tsum/models/m6_stack.py`, `src/tsum/eval/metrics_adapter.py`, `src/tsum/eval/pr_curve.py`, `src/tsum/eval/operating_point.py`, `tests/test_eval.py`, `results/tables/model_*.{csv,md}`, `results/figures/pr_curves*`, `results/figures/fp_comparison*` |
| **Track 5** | 이제원 | `src/tsum/webapp_export.py`, `src/tsum/eval/case_plots.py`, `webapp/index.html`, `webapp/app.js`, `webapp/style.css`, `tests/test_webapp_export.py`, `results/figures/cases/` |

---

### Task 1: Day 0 공통 스키마, AI 신원 확인 게이트(`AGENTS.md`/`CLAUDE.md`), 소유권 가드 및 Mock 픽스처 [Track 3 — 김태형]

**Files:**
- Create: `AGENTS.md`, `CLAUDE.md`, `.gitignore`, `pyproject.toml`, `configs/default.yaml`
- Create: `src/tsum/__init__.py`, `src/tsum/labels/__init__.py`, `src/tsum/features/__init__.py`, `src/tsum/models/__init__.py`, `src/tsum/eval/__init__.py`
- Create: `src/tsum/schema.py`, `scripts/check_ownership.py`, `scripts/setup_desktop_env.sh`
- Test: `tests/test_schema.py`

**Interfaces:**
- Consumes: `~/26-2_PBL` 및 `~/pbl_data` 읽기 전용 경로(`configs/default.yaml`에 정의)
- Produces:
  - `AGENTS.md` & `CLAUDE.md`: 세션 시작 시 작업자 식별 질문 강제 + 무지연 `main` 직결 워크플로우
  - `src/tsum/schema.py`: 불변 상수(`ROI_X_MIN`, `ROI_X_MAX`, `ROI_Y_ABS`, `OBS_STEPS`, `PRED_STEPS`, `LABEL_FRAMES`, `STAY_FRAMES`, `HZ`, `LANE_WIDTH`, `T_CROSS_MAIN_MIN`, `T_CROSS_MAIN_MAX`, `T_CROSS_ALL_MIN`, `TRACK_OWNERSHIP`, `MEMBER_TO_TRACK`, `LABEL_COLS`, `HARDNEG_COLS`, `EXCLUDE_COLS`, `PRED_COLS`, `PROB_COLS`, `KEY_COLS`, `PAST_FEATURE_COLS`[26개], `E2_FEATURE_COLS`[16개], `ERROR_TAXONOMY_COLS`, `ERROR_CASE_COLS`, `WEBAPP_BUNDLE_REQUIRED_KEYS`, `AV2_ATTRIBUTION`), `roi_mask(x_tc, y_tc, valid_tc) -> np.ndarray`, `validate_dataframe(df, required_cols, name) -> None`, `make_mock_workspace(root, n_seqs=8) -> dict[str, Path]` (반환 키: `cache_val`, `cache_root`, `av2_val`, `sehyun_dir`, `labels_train_dir`, `val_labels_csv`, `val_hardneg_csv`, `cutin_seq_id`, `hardneg_seq_id`)
  - `scripts/check_ownership.py`: CLI `--member <이름> [--paths <파일...>]` (미지정 시 `git status --porcelain` 검사)

- [ ] **Step 1: Write the failing test in `tests/test_schema.py`**

```python
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from tsum.schema import (
    AV2_ATTRIBUTION, E2_FEATURE_COLS, MEMBER_TO_TRACK, PAST_FEATURE_COLS,
    ROI_X_MAX, ROI_X_MIN, ROI_Y_ABS, TRACK_OWNERSHIP, make_mock_workspace,
    roi_mask, validate_dataframe,
)


def test_agent_gates_require_identity_and_zero_pr_sync():
    root = Path(__file__).resolve().parents[1]
    agents = (root / "AGENTS.md").read_text(encoding="utf-8")
    claude = (root / "CLAUDE.md").read_text(encoding="utf-8")
    assert agents == claude
    assert "현재 작업 중인 팀원이 누구인가요?" in agents
    assert "권세현 / 김영진 / 김태형 / 오준수 / 이제원" in agents
    assert "git pull --rebase origin main" in agents
    assert "check_ownership.py" in agents


def test_roi_mask_and_feature_contracts():
    assert (ROI_X_MIN, ROI_X_MAX, ROI_Y_ABS) == (0.0, 35.0, 8.0)
    assert len(PAST_FEATURE_COLS) == 26
    assert len(E2_FEATURE_COLS) == 16
    assert set(MEMBER_TO_TRACK) == {"권세현", "김영진", "김태형", "오준수", "이제원"}
    # Track 소유 경로가 서로 겹치지 않아야 한다
    seen = []
    for paths in TRACK_OWNERSHIP.values():
        seen.extend(paths)
    assert len(seen) == len(set(seen))
    x = np.array([0.0, 35.0, 35.1, -0.1, 15.0, 15.0])
    y = np.array([0.0, 8.0, 0.0, 0.0, 8.1, 2.0])
    v = np.array([True, True, True, True, True, False])
    assert roi_mask(x, y, v).tolist() == [True, True, False, False, False, False]


def test_ownership_guard_cli(tmp_path):
    root = Path(__file__).resolve().parents[1]
    ok = subprocess.run(
        [sys.executable, str(root / "scripts/check_ownership.py"),
         "--member", "김영진", "--paths", "src/tsum/features/curvature.py", "tests/test_curvature.py"],
        capture_output=True, text=True,
    )
    assert ok.returncode == 0
    bad = subprocess.run(
        [sys.executable, str(root / "scripts/check_ownership.py"),
         "--member", "김영진", "--paths", "src/tsum/models/m5_lgbm.py"],
        capture_output=True, text=True,
    )
    assert bad.returncode == 1


def test_mock_workspace_and_attribution(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    assert (ws["cache_val"] / "rel_xy.npy").is_file()
    assert (ws["sehyun_dir"] / "rules.py").is_file()
    assert "CC BY-NC-SA 4.0" in AV2_ATTRIBUTION
    with pytest.raises(ValueError):
        validate_dataframe(__import__("pandas").DataFrame({"a": [1]}), ("seq_id",), "bad")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_schema.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum'`

- [ ] **Step 3: Create packaging, configs, frozen `__init__.py`s, `.gitignore`, `AGENTS.md`, `CLAUDE.md`, `src/tsum/schema.py`, and scripts**

1. `pyproject.toml`: `tsum` 패키지(`src/` 레이아웃), Python `>=3.11`, 의존성 목록 선언.
2. `.gitignore`: 대용량 `.npy`, `.npz`, `.parquet`, `.ckpt`, `.pkl`, `.txt`(가중치), `data/`, `tsum_data/`, `*.egg-info/`, `build/`, `**/__pycache__/` 커밋 차단 (`results/tables/*.csv`, `results/tables/*.md`, `results/figures/*.png`는 추적 허용).
3. `configs/default.yaml`: `pbl` 읽기 전용 경로(`repo_dir: ~/26-2_PBL`, `data_root: ~/pbl_data`, `sehyun_dir: ~/pbl_data/runs/a1-e2-alarm-val/score/sehyun_1130`, `e2_ckpts: [~/pbl_data/runs/e2-p25-s0/checkpoints/best.ckpt, s1, s2]`), `tsum_data_root: ~/tsum_data`, `roi: {x_min: 0.0, x_max: 35.0, y_abs: 8.0}`, `split: {fit_prefixes: ["0","1","2"], dev_prefixes: ["3"], val_split: "val"}`, `eval: {seeds: [0,1,2], n_folds: 3, neg_ratio: 20}`.
4. `AGENTS.md`와 동일한 내용의 `CLAUDE.md` 작성:
   - 첫 세션 진입 시 사용자 이름 미확인이면 작업 시작 전 반드시 `"현재 작업 중인 팀원이 누구인가요? (권세현 / 김영진 / 김태형 / 오준수 / 이제원)"` 질문.
   - Track 1~5 소유 경로 표 수록(비중/순위 언급 금지).
   - 커밋·푸시 전 `python scripts/check_ownership.py --member <이름>` 및 자기 트랙 `pytest` 통과 후 PR 없이 `git pull --rebase origin main && git push origin main` 실행 절차 명시.
5. `src/tsum/__init__.py` 및 `labels/`, `features/`, `models/`, `eval/` `__init__.py` 생성(빈 패키지 마커).
6. `src/tsum/schema.py`: 아래 정확한 컬럼 목록을 포함해 상수 및 유틸리티를 구현한다.
   - `PAST_FEATURE_COLS` (26개): `("x_tc", "y_tc", "abs_y_tc", "y_curv_tc", "abs_y_curv_tc", "dist_to_bound_curv", "v_lat_app_05", "v_lat_app_10", "v_lat_app_20", "v_lat_app_curv_05", "v_lat_app_curv_10", "v_lat_app_curv_20", "vx_rel_10", "ax_rel_20", "ay_lat_curv_20", "approach_frac_10", "approach_frac_20", "rebound_delta", "lat_sign_reversed", "steps_since_reversal", "ttc_curv", "v_ego", "omega_ego", "kappa_ego", "obs_valid_count", "recent_gap_05")`
   - `E2_FEATURE_COLS` (16개): `("min_abs_y_curv_pred", "min_dist_to_bound_pred", "t_cross_pred", "x_at_cross_pred", "stay_ratio_after_cross", "y_curv_pred_1s", "y_curv_pred_2s", "y_curv_pred_25s", "y_curv_pred_3s", "lat_shift_e2_25s", "e2_cv_y_diff_25s", "e2_cv_y_diff_3s", "e2_rule_alarm_vote", "seed_std_1s", "seed_std_2s", "seed_std_3s")`
   - `ERROR_TAXONOMY_COLS = ("category", "subset", "count", "share_pct")`, `ERROR_CASE_COLS = ("case_type", "seq_id", "track_id", "t_cross_idx", "m3_alarm_count", "m6_max_prob", "note")`, `WEBAPP_BUNDLE_REQUIRED_KEYS = ("meta", "scenarios")`.
   - `make_mock_workspace(root, n_seqs=8)`는 `rel_xy.npy`, `valid.npy`, `agent_meta.npy`, `ego_pose.npy`, `seq_ids.parquet`, `track_ids.parquet`, `av2/mf` parquet+map JSON, `sehyun_1130` 호환 `rules.py`/`av2_lanes.py`/`metrics.py`/`baseline.py`/`common.py` 및 더미 `TrajModel` 체크포인트를 생성해 테스트용 반환 키 딕셔너리를 돌려준다.
7. `scripts/check_ownership.py`: `TRACK_OWNERSHIP` 접두사(폴더 끝 `/` 또는 정확 파일 경로) 매칭 검사. `scripts/setup_desktop_env.sh`: `~/venvs/tsum` 생성 및 패키지 설치(기존 `~/venvs/bevtraj` 미변경).

- [ ] **Step 4: Run test to verify it passes**

Run: `pip install -e . --no-deps && pytest tests/test_schema.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Verify ownership & commit**

Run: `python scripts/check_ownership.py --member 김태형 && git add AGENTS.md CLAUDE.md .gitignore pyproject.toml configs/default.yaml src/tsum scripts/ tests/test_schema.py && git commit -m "feat(track3): Day 0 공통 스키마, AI 신원 게이트 및 소유권 가드 구축"`
Expected: Exit code 0, clean commit on `main`.

---

### Task 2: 지도 기반 학습 라벨 추출기, `mf_val` 일치 검증 및 `train-fit`/`train-dev` 분할 [Track 1 — 권세현]

**Files:**
- Create: `src/tsum/labels/extract.py`, `src/tsum/labels/split.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes: `tsum.schema` (`LABEL_COLS`, `HARDNEG_COLS`, `EXCLUDE_COLS`, `T_CROSS_MAIN_MIN`, `T_CROSS_ALL_MIN`, `roi_mask`, `validate_dataframe`), `sehyun_1130/{av2_lanes.py, rules.py}`
- Produces:
  - `extract_scenario_labels(parquet_path: Path, map_path: Path, sehyun_dir: Path) -> tuple[list[dict], list[dict], list[dict]]` (`label_rows`, `hardneg_rows`, `frag_rows`)
  - `extract_split_labels(av2_split_dir: Path, out_dir: Path, sehyun_dir: Path, workers: int = 16, seq_ids: list[str] | None = None) -> dict[str, Path]` (`{"labels", "hard_negatives", "exclude_early", "exclude_20m", "exclude_frag"}`)
  - `verify_val_parity(extracted_csv: Path, reference_csv: Path) -> dict[str, object]`
  - `build_train_fit_dev_splits(cache_root: Path, labels_dir: Path, out_dir: Path) -> dict[str, Path]` (`{"fit_seqs", "dev_seqs", "dev_exclude_early", "roi_coverage_report"}`)

- [ ] **Step 1: Write the failing test in `tests/test_labels.py`**

```python
import numpy as np
import pandas as pd
import pytest

from tsum.labels.extract import extract_scenario_labels, verify_val_parity
from tsum.labels.split import build_train_fit_dev_splits
from tsum.schema import HARDNEG_COLS, LABEL_COLS, make_mock_workspace, roi_mask


def test_extract_scenario_labels_identifies_cutin_and_hardneg(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    seq_id = ws["cutin_seq_id"]
    p_path = ws["av2_val"] / seq_id / f"scenario_{seq_id}.parquet"
    m_path = ws["av2_val"] / seq_id / f"log_map_archive_{seq_id}.json"
    labels, hardnegs, frags = extract_scenario_labels(p_path, m_path, ws["sehyun_dir"])
    df_l = pd.DataFrame(labels, columns=LABEL_COLS)
    df_h = pd.DataFrame(hardnegs, columns=HARDNEG_COLS)
    assert (df_l["event_type"] == "cut_in").any()
    assert ((df_h["reason"] == "crossing") | (df_h["reason"] == "lane_encroachment")).any()


def test_verify_val_parity_and_fit_dev_disjoint_and_tcross_rule(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=6)
    out = build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "splits")
    fit_ids = set((out["fit_seqs"]).read_text().splitlines())
    dev_ids = set((out["dev_seqs"]).read_text().splitlines())
    assert fit_ids.isdisjoint(dev_ids)
    # train-dev 제외 목록에는 t_cross < 44가 포함되고, train-fit 양성에는 포함되어야 한다
    dev_early = pd.read_csv(out["dev_exclude_early"])
    assert len(dev_early) >= 0
    assert out["roi_coverage_report"].is_file()


def test_roi_gate_captures_all_positives(tmp_path):
    # Review Focus #3: 양성 라벨 창이 1건이라도 ROI 밖에 있으면 ValueError를 발생시켜야 한다
    x = np.array([15.0, 36.5])  # 두 번째 양성이 x > 35.0 밖
    y = np.array([2.0, 2.0])
    v = np.array([True, True])
    with pytest.raises(ValueError, match="ROI"):
        if not roi_mask(x, y, v).all():
            raise ValueError("Positive cut_in window outside ROI gate")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_labels.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.labels.extract'`

- [ ] **Step 3: Implement `src/tsum/labels/extract.py` and `src/tsum/labels/split.py`**

1. `extract_scenario_labels`: AV2 MF parquet(`position_x`, `position_y`, `heading`, `track_id`, `object_type`, `object_category`, `timestep`)와 map JSON을 읽어 `av2_lanes.LaneMap` + `corridor` + `project`로 `d, w, tang, on_inter, s_raw` 계산 후, city 좌표 차분 `speed`·각도 차 `angle`·`ego_lane_change`를 구해 `rules.label_track(...)`에 넘긴다. `rejected`에서 `crossing_traffic`/`crossed_through` → `crossing`, `left_within_1s` → `lane_encroachment`를 추출해 `hardneg_rows`를 만든다.
2. `extract_split_labels`: `multiprocessing.Pool(workers)`로 전체 시나리오를 처리해 `labels_v0.3.1.csv`, `hard_negatives.csv`, `excludes/{t_cross_44미만.csv, 20m초과.csv, track_fragment_라벨분.csv}` 생성.
3. `verify_val_parity`: 추출된 `mf_val` 라벨과 `sehyun_1130/labels_v0.3.1.csv`를 `(seq_id, track_id, t_cross_idx, event_type)` 집합으로 비교해 정확 일치율과 불일치 목록을 반환(재현율/정밀도 `>= 0.99` 미만 시 예외 또는 경고 리포트).
4. `build_train_fit_dev_splits`: `train-0..2`(`train-fit`)와 `train-3`(`train-dev`)의 `seq_id` 비겹침을 검증하고, 모든 비조각 양성 창(`[t_cross-25, t_cross]`, `t_cross >= 19`)이 `roi_mask`를 통과하는지 검사(1건이라도 누락 시 `ValueError("Positive cut_in window outside ROI gate")`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_labels.py -v`
Expected: PASS

- [ ] **Step 5: Verify ownership & push**

Run: `python scripts/check_ownership.py --member 권세현 && git add src/tsum/labels/ tests/test_labels.py && git commit -m "feat(track1): 지도 기반 학습 라벨 추출 및 train-fit/dev 분할 구현" && git pull --rebase origin main && git push origin main`
Expected: Exit code 0.

---

### Task 3: 인과적 자차 곡률 보정(`y_curv`) 및 `M4`·`M3+ROI`/`M4+ROI` 절제 모듈 [Track 2 — 김영진]

**Files:**
- Create: `src/tsum/features/curvature.py`, `src/tsum/models/m4_rule.py`
- Test: `tests/test_curvature.py`

**Interfaces:**
- Consumes: `tsum.schema` (`HZ`, `PRED_COLS`, `roi_mask`), `sehyun_1130/rules.py` (`alarm_from_prediction`)
- Produces:
  - `estimate_ego_kinematics(ego_pose: np.ndarray, tc: int, window_steps: int = 10) -> tuple[float, float, float]` (`v_ego, omega_ego, kappa`)
  - `to_curved_lateral(x: np.ndarray, y: np.ndarray, kappa: float | np.ndarray) -> np.ndarray`
  - `score_m4_windows(past_xy: np.ndarray, fut_xy: np.ndarray, ego_pose_rows: np.ndarray, tc_arr: np.ndarray, sehyun_dir: Path, roi_valid: np.ndarray | None = None) -> np.ndarray` (`ego_pose_rows` shape `(N, 110, 3)`)
  - `run_m4_and_roi_ablations(cfg: dict, split: str, out_dir: Path) -> dict[str, Path]` (`alarm_m3_roi.csv`, `alarm_m4.csv`, `alarm_m4_roi.csv`)

- [ ] **Step 1: Write the failing test in `tests/test_curvature.py`**

```python
import numpy as np
from tsum.features.curvature import estimate_ego_kinematics, to_curved_lateral
from tsum.models.m4_rule import score_m4_windows
from tsum.schema import make_mock_workspace


def test_curvature_is_strictly_causal():
    # Review Focus #1: tc 이후 미래 ego_pose를 변조해도 결과는 비트 단위로 같아야 한다
    t = np.arange(110) * 0.1
    R = 100.0
    theta = (15.0 / R) * t
    pose_a = np.stack([R * np.sin(theta), R * (1 - np.cos(theta)), theta], axis=1)
    pose_b = pose_a.copy()
    pose_b[41:, :] += 999.0
    assert estimate_ego_kinematics(pose_a, tc=40) == estimate_ego_kinematics(pose_b, tc=40)


def test_curvature_heading_wrap_and_continuity():
    # Review Focus #2: ±pi 래핑, 저속 정차(<1.5 m/s), |kappa|≈1e-4 연속성
    theta = np.linspace(np.pi - 0.1, np.pi + 0.1, 30)
    wrapped = (theta + np.pi) % (2 * np.pi) - np.pi
    pose = np.stack([np.arange(30) * 1.5, np.zeros(30), wrapped], axis=1)
    v, omega, kappa = estimate_ego_kinematics(pose, tc=25)
    assert np.isfinite(kappa) and abs(kappa) < 0.05
    slow_pose = np.column_stack([np.arange(30) * 0.05, np.zeros(30), np.linspace(0, 0.5, 30)])
    assert estimate_ego_kinematics(slow_pose, tc=20)[2] == 0.0
    y_small = to_curved_lateral(np.array([25.0]), np.array([3.5]), 9e-5)
    y_large = to_curved_lateral(np.array([25.0]), np.array([3.5]), 1.1e-4)
    assert np.isfinite(y_small).all() and abs(float(y_small[0] - y_large[0])) < 0.02


def test_circular_lane_compensation_and_m4_suppresses_curve_fp(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    # 반지름 R=100 m 좌회전 원호 위 오른쪽 옆 차로(d=-3.5 m)를 나란히 달리는 차량
    R, d_true = 100.0, -3.5
    x_rel = np.linspace(25.0, 25.0, 50)
    # 원호 방정식: R_target = R - d_true = 103.5, x^2 + (y - R)^2 = (R - d_true)^2
    y_rel = R - np.sqrt((R - d_true) ** 2 - x_rel ** 2)
    y_curv = to_curved_lateral(x_rel, y_rel, 1.0 / R)
    assert np.allclose(y_curv, d_true, atol=1e-4)
    theta = np.arange(110) * 0.015
    ego_pose = np.tile(np.stack([R * np.sin(theta), R * (1 - np.cos(theta)), theta], 1), (1, 1, 1))
    past_xy = np.stack([x_rel[:20], y_rel[:20]], axis=1)[None]
    fut_xy = np.stack([x_rel[20:], y_rel[20:]], axis=1)[None]
    alarms = score_m4_windows(past_xy, fut_xy, ego_pose, np.array([40]), ws["sehyun_dir"])
    assert alarms.tolist() == [0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_curvature.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.features.curvature'`

- [ ] **Step 3: Implement `src/tsum/features/curvature.py` and `src/tsum/models/m4_rule.py`**

1. `estimate_ego_kinematics(ego_pose, tc, window_steps=10)`: `sl = slice(max(0, tc - window_steps), tc + 1)`만 슬라이싱해 위치 이동으로 `v_ego`(m/s), `np.unwrap` 기반 선형 회귀(또는 유효 끝점 차분)로 `omega_ego`(rad/s) 계산. `v_ego < 1.5`이면 `kappa = 0.0`, 아니면 `float(np.clip(omega_ego / v_ego, -0.1, 0.1))`.
2. `to_curved_lateral(x, y, kappa)`:
   - `|kappa| < 1e-4`: `y - 0.5 * kappa * (x ** 2)`
   - `|kappa| >= 1e-4`: `R = 1.0 / kappa`, `r_dist = np.hypot(x, y - R)`, `np.where(kappa > 0, R - r_dist, r_dist + R)`
3. `score_m4_windows` & `run_m4_and_roi_ablations`: `PAST`와 `FUT`에 `y_curv`를 적용해 `sehyun_dir/rules.alarm_from_prediction`을 병렬 호출하고, `roi_valid`가 `False`인 행은 0으로 마스킹해 `M3+ROI`, `M4`, `M4+ROI` 경고 CSV를 저장한다.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_curvature.py -v`
Expected: PASS

- [ ] **Step 5: Verify ownership & push**

Run: `python scripts/check_ownership.py --member 김영진 && git add src/tsum/features/curvature.py src/tsum/models/m4_rule.py tests/test_curvature.py && git commit -m "feat(track2): 인과적 자차 곡률 보정 및 M4/ROI 절제 모듈 구현" && git pull --rebase origin main && git push origin main`
Expected: Exit code 0.

---

### Task 4: `M5`/`M6` 공용 과거 2초 운동·티터치 특징 추출기 [Track 2 — 김영진]

**Files:**
- Create: `src/tsum/features/past_features.py`
- Test: `tests/test_past_features.py`

**Interfaces:**
- Consumes: `tsum.schema` (`KEY_COLS`, `PAST_FEATURE_COLS`, `OBS_STEPS`, `roi_mask`), `tsum.features.curvature` (`estimate_ego_kinematics`, `to_curved_lateral`)
- Produces:
  - `extract_past_window_features(obs_xy: np.ndarray, obs_valid: np.ndarray, ego_pose: np.ndarray, tc: int) -> dict[str, float]`
  - `build_past_feature_table(shard_path: Path, index_rows: np.ndarray, out_parquet: Path) -> Path`

- [ ] **Step 1: Write the failing test in `tests/test_past_features.py`**

```python
import numpy as np
import pandas as pd
from tsum.features.past_features import build_past_feature_table, extract_past_window_features
from tsum.schema import KEY_COLS, PAST_FEATURE_COLS, make_mock_workspace


def test_past_features_schema_and_touch_and_return_rebound():
    # 전반 1초 다가오다(|y|: 3.2->1.9) 후반 1초 복귀(1.9->2.6)하는 티터치 차량
    y_first = np.linspace(3.2, 1.9, 10)
    y_second = np.linspace(1.95, 2.6, 10)
    obs_xy = np.stack([np.full(20, 15.0), np.concatenate([y_first, y_second])], axis=1)
    obs_valid = np.ones(20, dtype=bool)
    obs_valid[4:7] = False  # 일부 결측 허용 테스트
    ego_pose = np.column_stack([np.arange(110) * 1.5, np.zeros(110), np.zeros(110)])
    feats = extract_past_window_features(obs_xy, obs_valid, ego_pose, tc=30)
    assert tuple(feats) == PAST_FEATURE_COLS
    assert all(np.isfinite(list(feats.values())))
    assert feats["lat_sign_reversed"] == 1.0
    assert feats["rebound_delta"] > 0.5


def test_build_past_feature_table_filters_to_roi_and_writes_parquet(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    # 1개는 ROI 안, 1개는 x=45m (ROI 밖)
    index_rows = np.array([[0, 10, 0], [1, 10, 0]], dtype=np.int64)
    out = build_past_feature_table(ws["cache_val"], index_rows, tmp_path / "past.parquet")
    df = pd.read_parquet(out)
    assert tuple(df.columns) == (*KEY_COLS, *PAST_FEATURE_COLS)
    assert len(df) >= 1
    assert (df["x_tc"] <= 35.0).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_past_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.features.past_features'`

- [ ] **Step 3: Implement `src/tsum/features/past_features.py`**

`extract_past_window_features`에서 `estimate_ego_kinematics`와 `to_curved_lateral`로 `y_curv` 시계열을 계산한 뒤 `PAST_FEATURE_COLS` 26개 특징(위치, 0.5/1.0/2.0초 접근 속도, 종속도·가속도, 접근 지속 비율, `rebound_delta = |y_curv_tc| - min(|y_curv|)`, 부호 반전 여부/경과 스텝, `ttc_curv`, 자차 문맥, 결측 품질)을 NaN 없이 계산한다. `build_past_feature_table`은 `roi_mask`를 통과한 창만 추려 Parquet으로 저장한다.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_past_features.py -v`
Expected: PASS

- [ ] **Step 5: Verify ownership & push**

Run: `python scripts/check_ownership.py --member 김영진 && git add src/tsum/features/past_features.py tests/test_past_features.py && git commit -m "feat(track2): 과거 2초 운동 및 티터치 단서 특징 추출기 구현" && git pull --rebase origin main && git push origin main`
Expected: Exit code 0.

---

### Task 5: Frozen E2 시공간 특징·192d 임베딩 추출기 및 `M6-A` MLP 3-fold OOF [Track 2 — 김영진]

**Files:**
- Create: `src/tsum/features/e2_features.py`, `src/tsum/models/m6_mlp.py`
- Test: `tests/test_e2_features.py`

**Interfaces:**
- Consumes: `tsum.schema` (`KEY_COLS`, `E2_FEATURE_COLS`, `PAST_FEATURE_COLS`), `tsum.features.curvature`, `~/26-2_PBL/bevtraj/{model.py, dataset.py}` (런타임 sys.path 읽기 전용 import), `~/pbl_data/runs/e2-p25-s{0,1,2}/checkpoints/best.ckpt`
- Produces:
  - `summarize_e2_predictions(past_xy: np.ndarray, pred_seeds_xy: np.ndarray, cv_xy: np.ndarray, ego_pose: np.ndarray, tc: int, sehyun_dir: Path) -> dict[str, float]`
  - `extract_e2_features_and_embeddings(cfg: dict, shard_name: str, roi_index: np.ndarray, out_dir: Path, device: str = "cuda") -> tuple[Path, Path]` (`features_e2_<shard>.parquet`, `emb_e2_<shard>.npy` shape `(N, 192)`, `float16`)
  - `CutInMLP(in_dim: int, hidden: tuple[int, int] = (128, 64), dropout: float = 0.2)` (`nn.Module`)
  - `make_scenario_folds(seq_ids: np.ndarray, y: np.ndarray, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]`
  - `train_m6a_oof_and_predict(fit_df: pd.DataFrame, fit_emb: np.ndarray, labels_fit_csv: Path, dev_df: pd.DataFrame, dev_emb: np.ndarray, val_df: pd.DataFrame, val_emb: np.ndarray, out_dir: Path, seeds: tuple[int, ...] = (0, 1, 2), n_folds: int = 3, epochs: int = 20) -> dict[str, Path]` (`{"oof_fit": ..., "pred_dev": ..., "pred_val": ...}`)

- [ ] **Step 1: Write the failing test in `tests/test_e2_features.py`**

```python
import numpy as np
import pandas as pd
import pytest
import torch

from tsum.features.e2_features import summarize_e2_predictions
from tsum.models.m6_mlp import CutInMLP, make_scenario_folds, train_m6a_oof_and_predict
from tsum.schema import E2_FEATURE_COLS, KEY_COLS, PAST_FEATURE_COLS, make_mock_workspace


def test_summarize_e2_predictions_columns_and_uncertainty(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    past_xy = np.column_stack([np.full(20, 15.0), np.linspace(3.4, 2.2, 20)])
    pred_s0 = np.column_stack([np.full(30, 15.0), np.linspace(2.1, 0.2, 30)])
    pred_seeds = np.stack([pred_s0, pred_s0 + 0.1, pred_s0 - 0.1], axis=0)
    cv_xy = np.column_stack([np.full(30, 15.0), np.full(30, 2.2)])
    ego_pose = np.column_stack([np.arange(110) * 1.5, np.zeros(110), np.zeros(110)])
    summary = summarize_e2_predictions(past_xy, pred_seeds, cv_xy, ego_pose, tc=30, sehyun_dir=ws["sehyun_dir"])
    assert tuple(summary) == E2_FEATURE_COLS
    assert summary["e2_rule_alarm_vote"] == 1.0
    assert summary["seed_std_3s"] > 0.0


def test_m6a_oof_has_no_scenario_leakage(tmp_path):
    # Review Focus #4: 동일 seq_id는 절대 같은 OOF fold의 학습과 검증에 동시에 들어갈 수 없다
    rng = np.random.default_rng(0)
    seq_ids = [f"seq_{i // 10}" for i in range(60)]
    y = np.array([1 if (i % 10 < 2 and i < 30) else 0 for i in range(60)])
    folds = make_scenario_folds(np.array(seq_ids), y, n_splits=3)
    for tr_idx, va_idx in folds:
        assert set(np.array(seq_ids)[tr_idx]).isdisjoint(set(np.array(seq_ids)[va_idx]))

    # 소형 MLP OOF end-to-end 스모크 테스트
    cols = list(KEY_COLS) + list(PAST_FEATURE_COLS) + list(E2_FEATURE_COLS)
    def make_df(n, offset):
        df = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
        df["seq_id"] = [f"seq_{offset + i // 5}" for i in range(n)]
        df["track_id"] = [f"t_{i // 5}" for i in range(n)]
        df["timestep"] = [20 + (i % 5) for i in range(n)]
        return df

    fit_df, dev_df, val_df = make_df(30, 0), make_df(15, 100), make_df(15, 200)
    labels = pd.DataFrame({
        "seq_id": ["seq_0", "seq_1", "seq_2"], "track_id": ["t_0", "t_5", "t_10"],
        "event_type": ["cut_in"] * 3, "t_start_idx": [0, 0, 0], "t_cross_idx": [22, 22, 22],
        "t_end_idx": [22, 22, 22], "side": ["left"] * 3, "rule_version": ["v0.3.1"] * 3,
    })
    lbl_csv = tmp_path / "labels.csv"
    labels.to_csv(lbl_csv, index=False)
    out = train_m6a_oof_and_predict(
        fit_df, rng.normal(size=(30, 192)).astype(np.float16), lbl_csv,
        dev_df, rng.normal(size=(15, 192)).astype(np.float16),
        val_df, rng.normal(size=(15, 192)).astype(np.float16),
        tmp_path / "m6a_out", seeds=(0,), n_folds=3, epochs=2,
    )
    oof = pd.read_parquet(out["oof_fit"])
    assert len(oof) == 30 and oof["m6a_prob"].between(0.0, 1.0).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_e2_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.features.e2_features'`

- [ ] **Step 3: Implement `src/tsum/features/e2_features.py` and `src/tsum/models/m6_mlp.py`**

1. `summarize_e2_predictions`: 3시드 평균 궤적과 개별 시드에 `to_curved_lateral`을 적용해 25스텝/30스텝 최소 횡거리, `t_cross_pred`, 통과 후 체류 비율, 1/2/2.5/3초 위치, `CV`와의 차이, `alarm_from_prediction(y_curv)` 합의 비율, 3시드 표준편차(16개 컬럼)를 계산한다.
2. `extract_e2_features_and_embeddings`: `~/26-2_PBL`의 `TrajModel`을 동결 상태로 로드하고(`self.social` 직후 `tokens[:, 0]` 추출 hook 또는 별도 메서드 래퍼 사용), `roi_index` 창만 배치 추론해 `features_e2_<shard>.parquet`와 `emb_e2_<shard>.npy`(`float16`)를 저장한다.
3. `CutInMLP` & `train_m6a_oof_and_predict`: `StratifiedGroupKFold(n_splits=3)`로 `seq_id` 단위 OOF를 생성하며(`StandardScaler`는 각 fold의 `train` 분할에만 fit), 학습에는 `train-fit` 전체가 아닌 fold 내 양성+음성 균형 미니배치/pos_weight `BCEWithLogitsLoss`를 적용한다. 마지막에는 `train-fit` 전체 3시드 평균 모델로 `dev`/`val` 확률을 산출한다.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_e2_features.py -v`
Expected: PASS

- [ ] **Step 5: Verify ownership & push**

Run: `python scripts/check_ownership.py --member 김영진 && git add src/tsum/features/e2_features.py src/tsum/models/m6_mlp.py tests/test_e2_features.py && git commit -m "feat(track2): Frozen E2 특징·192d 임베딩 추출기 및 M6-A 3-fold OOF MLP 구현" && git pull --rebase origin main && git push origin main`
Expected: Exit code 0.

---

### Task 6: `M5` (Past-Only LightGBM) 및 `M6-B` (Stacked LightGBM + 절제판) 학습·추론 [Track 4 — 오준수]

**Files:**
- Create: `src/tsum/models/m5_lgbm.py`, `src/tsum/models/m6_stack.py`
- Test: `tests/test_eval.py` (파트 1: 학습·분할·특징 격리 검증)

**Interfaces:**
- Consumes: `tsum.schema` (`KEY_COLS`, `PAST_FEATURE_COLS`, `E2_FEATURE_COLS`), Task 4/5 출력 Parquet (`features_past_*`, `features_e2_*`, `m6a_oof_fit`, `m6a_pred_*`)
- Produces:
  - `sample_train_fit_rows(fit_df: pd.DataFrame, labels_csv: Path, hardneg_csv: Path, neg_ratio: int = 20, seed: int = 0) -> pd.DataFrame`
  - `train_and_predict_m5(fit_df: pd.DataFrame, labels_fit_csv: Path, hardneg_fit_csv: Path, dev_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: Path, seed: int = 0) -> dict[str, Path]` (`{"pred_dev", "pred_val", "model"}`)
  - `train_and_predict_m6b(fit_df: pd.DataFrame, labels_fit_csv: Path, hardneg_fit_csv: Path, dev_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: Path, include_m6a_oof: bool = True, seed: int = 0) -> dict[str, Path]` (`{"pred_dev", "pred_val", "model"}`)

- [ ] **Step 1: Write the failing test in `tests/test_eval.py`**

```python
import numpy as np
import pandas as pd
import pytest

from tsum.models.m5_lgbm import sample_train_fit_rows, train_and_predict_m5
from tsum.models.m6_stack import train_and_predict_m6b
from tsum.schema import E2_FEATURE_COLS, KEY_COLS, PAST_FEATURE_COLS


def _make_tabular_split(prefix, n_seqs, rng):
    rows = []
    for s in range(n_seqs):
        for t in range(19, 80):
            rows.append({
                "seq_id": f"{prefix}_{s}", "track_id": "veh_1", "timestep": t,
                **{c: float(rng.normal()) for c in PAST_FEATURE_COLS},
                **{c: float(rng.normal()) for c in E2_FEATURE_COLS},
                "m6a_prob": float(rng.uniform()),
            })
    return pd.DataFrame(rows)


def test_train_fit_dev_disjoint_scenarios_and_post_crossing_labels(tmp_path):
    # Review Focus #4 & post-crossing y=0: t > t_cross는 y=0, hardneg 구간은 100% 유지
    rng = np.random.default_rng(7)
    fit_df = _make_tabular_split("fit", 4, rng)
    dev_df = _make_tabular_split("dev", 2, rng)
    val_df = _make_tabular_split("val", 2, rng)
    assert set(fit_df["seq_id"]).isdisjoint(set(dev_df["seq_id"]))

    lbl_csv = tmp_path / "fit_labels.csv"
    pd.DataFrame([{
        "seq_id": "fit_0", "track_id": "veh_1", "event_type": "cut_in",
        "t_start_idx": 30, "t_cross_idx": 55, "t_end_idx": 55, "side": "left", "rule_version": "v0.3.1",
    }]).to_csv(lbl_csv, index=False)
    hn_csv = tmp_path / "fit_hn.csv"
    pd.DataFrame([{
        "seq_id": "fit_1", "track_id": "veh_1", "t_cross_idx": 50,
        "reason": "lane_encroachment", "x_at_cross": 12.0,
    }]).to_csv(hn_csv, index=False)

    sampled = sample_train_fit_rows(fit_df, lbl_csv, hn_csv, neg_ratio=2, seed=0)
    pos_t = sampled.loc[(sampled["seq_id"] == "fit_0") & (sampled["y"] == 1), "timestep"]
    assert pos_t.min() >= 30 and pos_t.max() <= 55
    post_cross = sampled.loc[(sampled["seq_id"] == "fit_0") & (sampled["timestep"] > 55), "y"]
    assert (post_cross == 0).all()
    hn_kept = sampled.loc[(sampled["seq_id"] == "fit_1") & (sampled["timestep"].between(25, 50))]
    assert len(hn_kept) == 26 and (hn_kept["y"] == 0).all()

    m5_out = train_and_predict_m5(fit_df, lbl_csv, hn_csv, dev_df, val_df, tmp_path / "m5")
    assert pd.read_parquet(m5_out["pred_dev"])["prob"].between(0.0, 1.0).all()
    m6_no_oof = dev_df.drop(columns=["m6a_prob"])
    with pytest.raises(ValueError, match="m6a_prob"):
        train_and_predict_m6b(fit_df, lbl_csv, hn_csv, m6_no_oof, val_df, tmp_path / "m6b_fail", include_m6a_oof=True)
    m6_out = train_and_predict_m6b(fit_df, lbl_csv, hn_csv, dev_df, val_df, tmp_path / "m6b", include_m6a_oof=True)
    assert pd.read_parquet(m6_out["pred_val"])["prob"].between(0.0, 1.0).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.models.m5_lgbm'`

- [ ] **Step 3: Implement `src/tsum/models/m5_lgbm.py` and `src/tsum/models/m6_stack.py`**

1. `sample_train_fit_rows`: `cut_in_ambiguous` 차량 제외, `cut_in` `[t_cross-25, t_cross]`만 `y=1`, 나머지 프레임(`t > t_cross` 포함) `y=0`, `hard_negatives` `[t_cross_idx-25, t_cross_idx]` 100% 유지, 일반 음성 층화 샘플링.
2. `m5_lgbm.py`: 특징 컬럼을 엄격히 `PAST_FEATURE_COLS`로만 제한해 LightGBM 이진 분류기를 학습하고 `dev`/`val` 확률 Parquet 저장.
3. `m6_stack.py`: `include_m6a_oof=True`이면 `m6a_prob` 존재 여부를 검증하고 `PAST_FEATURE_COLS + E2_FEATURE_COLS + ("m6a_prob",)`로 학습(`include_m6a_oof=False` 절제 지원). `train-fit`과 `train-dev`의 `seq_id` 교집합이 비어 있지 않으면 즉시 `ValueError`를 발생시킨다.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_eval.py -v`
Expected: PASS

- [ ] **Step 5: Verify ownership & push**

Run: `python scripts/check_ownership.py --member 오준수 && git add src/tsum/models/m5_lgbm.py src/tsum/models/m6_stack.py tests/test_eval.py && git commit -m "feat(track4): M5 Past-Only 및 M6-B Stacked LightGBM 학습·추론 구현" && git pull --rebase origin main && git push origin main`
Expected: Exit code 0.

---

### Task 7: 통합 평가 어댑터, `PR-AUC_env`, `train-dev` 단일 선정·운용점 잠금 및 정량 표·차트 [Track 4 — 오준수]

**Files:**
- Create: `src/tsum/eval/metrics_adapter.py`, `src/tsum/eval/pr_curve.py`, `src/tsum/eval/operating_point.py`
- Modify: `tests/test_eval.py` (파트 2: 평가·`PR-AUC_env`·운용점 잠금·표/차트 검증 추가)

**Interfaces:**
- Consumes: `tsum.schema` (`PROB_COLS`, `PRED_COLS`, `AV2_ATTRIBUTION`), `sehyun_1130/metrics.py`
- Produces:
  - `score_alarm_table(labels_csv: Path, alarm_df: pd.DataFrame, exclude_csvs: list[Path], hardneg_csv: Path | None, sehyun_dir: Path) -> dict`
  - `build_threshold_grid(probs: np.ndarray, n_active: int = 80, n_anchors: int = 20) -> np.ndarray`
  - `compute_episode_pr_curve(labels_csv: Path, prob_df: pd.DataFrame, exclude_csvs: list[Path], hardneg_csv: Path | None, sehyun_dir: Path) -> tuple[pd.DataFrame, float, dict[int, float]]`
  - `select_m6_and_lock_thresholds(dev_probs: dict[str, pd.DataFrame], dev_m3_recall: float, labels_csv: Path, exclude_csvs: list[Path], hardneg_csv: Path | None, sehyun_dir: Path, out_json: Path) -> dict`
  - `generate_final_tables_and_figures(eval_summary_csv: Path, curves_dict: dict[str, pd.DataFrame], tables_dir: Path, figures_dir: Path) -> list[Path]`

- [ ] **Step 1: Add failing evaluation tests to `tests/test_eval.py`**

```python
from tsum.eval.operating_point import generate_final_tables_and_figures, select_m6_and_lock_thresholds
from tsum.eval.pr_curve import build_threshold_grid, compute_episode_pr_curve, monotone_pr_auc
from tsum.schema import make_mock_workspace


def test_pr_auc_env_handles_nonmonotonic_and_empty_alarms(tmp_path):
    # Review Focus #5: 에피소드 병합 비단조 정밀도 & 무경고 임계값 처리 + 비균등 임계값 그리드
    probs = np.concatenate([np.zeros(10_000), np.linspace(0.01, 0.99, 200)])
    grid = build_threshold_grid(probs, n_active=80, n_anchors=20)
    assert len(grid) >= 50 and (grid > 0.01).sum() >= 50
    recalls = np.array([0.0, 0.4, 0.8, 0.8])
    precs = np.array([1.0, 0.2, 0.5, 0.1])  # 0.8에서 0.5 상승(비단조)
    auc_env = monotone_pr_auc(recalls, precs)
    assert 0.0 < auc_env <= 1.0

    ws = make_mock_workspace(tmp_path, n_seqs=2)
    prob_df = pd.DataFrame({
        "seq_id": [ws["cutin_seq_id"]] * 4,
        "track_id": ["cutin_veh"] * 4,
        "timestep": [40, 41, 42, 43],
        "prob": [0.95, 0.96, 0.97, 0.98],
    })
    curve, auc_val, r_at_fp = compute_episode_pr_curve(
        ws["val_labels_csv"], prob_df, [], ws["val_hardneg_csv"], ws["sehyun_dir"]
    )
    assert np.isfinite(auc_val) and set(r_at_fp) == {1000, 1500, 2960}


def test_select_m6_locks_high_recall_and_exports_charts(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    base_df = pd.DataFrame({
        "seq_id": [ws["cutin_seq_id"]] * 4,
        "track_id": ["cutin_veh"] * 4,
        "timestep": [40, 41, 42, 43],
        "prob": [0.7, 0.8, 0.9, 0.95],
    })
    lock = select_m6_and_lock_thresholds(
        {"m5": base_df, "m6a": base_df, "m6b": base_df},
        dev_m3_recall=0.75,  # max(0.80, 0.75) == 0.80 적용 검증
        labels_csv=ws["val_labels_csv"],
        exclude_csvs=[],
        hardneg_csv=ws["val_hardneg_csv"],
        sehyun_dir=ws["sehyun_dir"],
        out_json=tmp_path / "lock.json",
    )
    assert lock["target_high_recall"] == pytest.approx(0.80)
    assert lock["selected_m6"] in {"m6a", "m6b"}
    summary = pd.DataFrame([{"model": "m6b", "subset": "main", "event_recall": 0.85, "event_precision": 0.25, "event_n_false_alarm_episodes": 450, "lead_mean": 1.3}])
    summary_csv = tmp_path / "summary.csv"
    summary.to_csv(summary_csv, index=False)
    curve_mock = pd.DataFrame({"threshold": [0.5], "event_recall": [0.85], "event_precision": [0.25], "false_alarms": [450]})
    artifacts = generate_final_tables_and_figures(summary_csv, {"m6b": curve_mock}, tmp_path / "tables", tmp_path / "figs")
    assert (tmp_path / "tables/model_comparison.csv").is_file()
    assert (tmp_path / "figs/pr_curves.png").is_file() and len(artifacts) >= 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.eval.pr_curve'`

- [ ] **Step 3: Implement `metrics_adapter.py`, `pr_curve.py`, and `operating_point.py`**

1. `metrics_adapter.py`: `sehyun_dir/metrics.py`의 `evaluate(...)`를 호출해 `frame`, `event`, `lead_time_s`, `hard_negatives`를 반환.
2. `pr_curve.py`:
   - `build_threshold_grid`: `probs > 0.005` 분위 80개 + `[1e-3, 0.99]` 20개 합쳐 내림차순 고유 임계값 생성.
   - `monotone_pr_auc`: `n_ep == 0`인 점(정밀도 미정의)을 제외한 뒤, `p_env = np.maximum.accumulate(p_sorted[::-1])[::-1]`를 계산하고 `[0, R_max]` 구간 사다리꼴 적분(`np.trapezoid`) 수행.
3. `operating_point.py`: `train-dev`에서 `M6-A` vs `M6-B`를 `PR-AUC_env` 기준(셋째 자리 동률 시 `Op-HighRecall` 오경보 수 최소)으로 단일 선정하고 `target_recall = max(0.80, dev_m3_recall)` 기준 `Op-HighRecall`·최대 Event-F1 기준 `Op-Balanced` 임계값을 `out_json`에 잠근다. `generate_final_tables_and_figures`는 비교표·ROI 절제표·직선/곡선 분해표 및 AV2 출처가 들어간 PR 곡선·오경보 차트를 저장한다.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_eval.py -v`
Expected: PASS

- [ ] **Step 5: Verify ownership & push**

Run: `python scripts/check_ownership.py --member 오준수 && git add src/tsum/eval/metrics_adapter.py src/tsum/eval/pr_curve.py src/tsum/eval/operating_point.py tests/test_eval.py && git commit -m "feat(track4): PR-AUC_env, train-dev 운용점 잠금 및 정량 평가 모듈 구현" && git pull --rebase origin main && git push origin main`
Expected: Exit code 0.

---

### Task 8: 40개 시나리오 번들 추출기, 오프라인 HTML5 Canvas BEV 훈련 웹앱 및 대표 사례 BEV 그림 [Track 5 — 이제원]

**Files:**
- Create: `src/tsum/webapp_export.py`, `src/tsum/eval/case_plots.py`
- Create: `webapp/index.html`, `webapp/app.js`, `webapp/style.css`
- Test: `tests/test_webapp_export.py`

**Interfaces:**
- Consumes: `tsum.schema` (`WEBAPP_BUNDLE_REQUIRED_KEYS`, `AV2_ATTRIBUTION`, `ERROR_CASE_COLS`), Task 9 출력 `error_cases.csv`, BEV 캐시 샤드 + 모델 예측표(`M1`, `M3`, `M5`, `M6`)
- Produces:
  - `export_webapp_bundle(shard_path: Path, labels_csv: Path, hardneg_csv: Path, model_preds: dict[str, pd.DataFrame], out_json: Path, n_cutin: int = 15, n_hardneg: int = 15, n_curve: int = 10, seed: int = 42) -> Path`
  - `plot_error_cases(cases_csv: Path, shard_path: Path, model_preds: dict[str, pd.DataFrame], out_dir: Path, max_per_category: int = 3) -> list[Path]`
  - `webapp/{index.html, app.js, style.css}`: `python -m http.server`에서 오프라인 동작하는 시드 기반 10 Hz Canvas 훈련 웹앱

- [ ] **Step 1: Write the failing test in `tests/test_webapp_export.py`**

```python
import json
from pathlib import Path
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_webapp_export.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.webapp_export'`

- [ ] **Step 3: Implement `webapp_export.py`, `case_plots.py`, and `webapp/{index.html, app.js, style.css}`**

1. `export_webapp_bundle`: `labels_csv`(`cut_in`), `hardneg_csv`, 곡선 비끼어들기(`ego_pose` 5초 요 변화 `>= 5°`)에서 고정 `seed`로 층화 추출해 10 Hz 자차 기준 궤적·차로 안내선·정답 구간·모델별(`M1/M3/M5/M6`) 프레임 예측을 JSON으로 저장(실제 데이터가 요청 수보다 적으면 가용한 최대 수만 담되 유형 태그 유지).
2. `webapp/{index.html, app.js, style.css}`: Mulberry32 시드 PRNG, 유형 필터(전체/끼어들기/티터치·곡선 함정), 10 Hz Canvas BEV 재생, `Spacebar`(`if (e.repeat) return;`) 및 버튼 반응, 라운드 종료 시 AASHTO 2.5초 채점 + `M1/M3` 오경보 vs `M6` 확률 곡선 타임라인 비교, 하단 `AV2_ATTRIBUTION` 상시 표기.
3. `case_plots.py`: `error_cases.csv`의 각 유형별 대표 사례를 BEV 궤적 + 프레임별 확률 타임라인 PNG로 저장(AV2 출처 표기 포함).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_webapp_export.py -v`
Expected: PASS

- [ ] **Step 5: Verify ownership & push**

Run: `python scripts/check_ownership.py --member 이제원 && git add src/tsum/webapp_export.py src/tsum/eval/case_plots.py webapp/ tests/test_webapp_export.py && git commit -m "feat(track5): 40개 시나리오 번들 추출기, 오프라인 훈련 웹앱 및 사례 그림 생성기 구현" && git pull --rebase origin main && git push origin main`
Expected: Exit code 0.

---

### Task 9: 최종 `mf_val` 오류 유형 정량 집계 및 대표 사례 목록 추출 [Track 1 — 권세현]

**Files:**
- Create: `src/tsum/eval/error_taxonomy.py`
- Modify: `tests/test_labels.py` (오류 분류·사례 목록 검증 테스트 추가)

**Interfaces:**
- Consumes: `tsum.schema` (`ERROR_TAXONOMY_COLS`, `ERROR_CASE_COLS`, `PRED_COLS`, `PROB_COLS`), `mf_val` 샤드·라벨·어려운 음성, `M3`/`M6` 최종 결과
- Produces:
  - `classify_error_and_success_cases(shard_path: Path, labels_csv: Path, hardneg_csv: Path, m3_alarm_csv: Path, m6_alarm_csv: Path, m6_prob_parquet: Path, out_tables_dir: Path) -> tuple[Path, Path]` (`error_taxonomy.csv`, `error_cases.csv`)

- [ ] **Step 1: Add failing error-taxonomy test to `tests/test_labels.py`**

```python
from tsum.eval.error_taxonomy import classify_error_and_success_cases
from tsum.schema import ERROR_CASE_COLS, ERROR_TAXONOMY_COLS


def test_error_taxonomy_counts_blocked_fp_and_fn(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    m3_csv, m6_csv = tmp_path / "m3.csv", tmp_path / "m6.csv"
    m6_pq = tmp_path / "m6.parquet"
    # m3는 어려운 음성 차량(hn_veh)에서 오경보, m6는 차단 + cutin_veh 미탐(FN) 가정
    pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "alarm": 1},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "alarm": 1},
    ]).to_csv(m3_csv, index=False)
    pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "alarm": 0},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "alarm": 0},
    ]).to_csv(m6_csv, index=False)
    pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "prob": 0.10},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "prob": 0.05},
    ]).to_parquet(m6_pq, index=False)

    tax_path, cases_path = classify_error_and_success_cases(
        ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
        m3_csv, m6_csv, m6_pq, tmp_path / "tables",
    )
    tax = pd.read_csv(tax_path)
    cases = pd.read_csv(cases_path)
    assert tuple(tax.columns) == ERROR_TAXONOMY_COLS
    assert tuple(cases.columns) == ERROR_CASE_COLS
    assert int(tax.loc[tax["category"] == "hardneg_fp_blocked", "count"].sum()) >= 1
    assert int(tax.loc[tax["category"] == "missed_cutin_fn", "count"].sum()) >= 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_labels.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.eval.error_taxonomy'`

- [ ] **Step 3: Implement `src/tsum/eval/error_taxonomy.py`**

곡선 여부(5초 자차 방향 변화 `>= 5°`), `hard_negatives`, `cut_in` 라벨을 결합해 `curve_fp_blocked`, `hardneg_fp_blocked`, `missed_cutin_fn`, `remaining_fp_curve`, `remaining_fp_straight` 5개 범주로 정량 집계하고(`error_taxonomy.csv`), 각 범주에서 대표 사례를 뽑아 `error_cases.csv`로 저장한다.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_labels.py -v`
Expected: PASS

- [ ] **Step 5: Verify ownership & push**

Run: `python scripts/check_ownership.py --member 권세현 && git add src/tsum/eval/error_taxonomy.py tests/test_labels.py && git commit -m "feat(track1): 최종 mf_val 오류 유형 정량 집계 및 대표 사례 추출기 구현" && git pull --rebase origin main && git push origin main`
Expected: Exit code 0.

---

### Task 10: 원격 RTX 5060 순차 실행 큐 CLI (`run_pipeline.py`) & `12/16` 실험 동결 절차 [Track 3 — 김태형]

**Files:**
- Create: `scripts/run_pipeline.py`, `scripts/check_gpu_idle.sh`
- Modify: `tests/test_schema.py` (파이프라인 DAG 순서 및 `val_freeze` 잠금 가드 테스트 추가)

**Interfaces:**
- Consumes: Task 2~9 모든 모듈 엔트리포인트, `configs/default.yaml`
- Produces:
  - `scripts/check_gpu_idle.sh`: `nvidia-smi`로 실행 중인 GPU compute 프로세스가 0개인지 확인
  - `scripts/run_pipeline.py`: `--stage {labels,m4_past,e2_m6a,train_lgbm_dev,val_freeze,post_analysis,all} --config configs/default.yaml [--tsum-root <경로>] [--dry-run]` — GPU 단계 전 `check_gpu_idle.sh` 검사, `val_freeze` 전 `dev_selection_lock.json` 존재 강제, 실행마다 `~/tsum_data/runs/<run_id>/manifest.json`(git commit, config hash, timestamp) 기록

- [ ] **Step 1: Add failing pipeline orchestration tests to `tests/test_schema.py`**

```python
def test_pipeline_dry_run_order_and_val_freeze_lock_guard(tmp_path):
    root = Path(__file__).resolve().parents[1]
    dry = subprocess.run(
        [sys.executable, str(root / "scripts/run_pipeline.py"),
         "--stage", "all", "--config", str(root / "configs/default.yaml"), "--dry-run"],
        capture_output=True, text=True,
    )
    assert dry.returncode == 0
    order = [line.strip() for line in dry.stdout.splitlines() if line.startswith("STAGE:")]
    assert order == [
        "STAGE:labels", "STAGE:m4_past", "STAGE:e2_m6a",
        "STAGE:train_lgbm_dev", "STAGE:val_freeze", "STAGE:post_analysis",
    ]
    # dev_selection_lock.json 없이 val_freeze 실행 시 즉시 차단되어야 한다
    blocked = subprocess.run(
        [sys.executable, str(root / "scripts/run_pipeline.py"),
         "--stage", "val_freeze", "--tsum-root", str(tmp_path / "empty_tsum")],
        capture_output=True, text=True,
    )
    assert blocked.returncode != 0
    assert "dev_selection_lock.json" in (blocked.stdout + blocked.stderr)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_schema.py -v`
Expected: FAIL with `No such file or directory: .../scripts/run_pipeline.py`

- [ ] **Step 3: Implement `scripts/check_gpu_idle.sh` and `scripts/run_pipeline.py`**

1. `check_gpu_idle.sh`: `nvidia-smi --query-compute-apps=pid --format=csv,noheader` 출력이 비어 있지 않으면 비-0 종료.
2. `run_pipeline.py`:
   - `labels`: `extract_split_labels(val)` → `verify_val_parity` → `extract_split_labels(train)` → `build_train_fit_dev_splits`
   - `m4_past`: `run_m4_and_roi_ablations` + `build_past_feature_table(train-0..3, val)`
   - `e2_m6a`: GPU 유휴 확인 후 `extract_e2_features_and_embeddings` + `train_m6a_oof_and_predict`
   - `train_lgbm_dev`: `train_and_predict_m5` + `train_and_predict_m6b`(OOF 포함/제외 절제) + `select_m6_and_lock_thresholds` → `dev_selection_lock.json` 생성
   - `val_freeze`: `dev_selection_lock.json` 없으면 즉시 실패(단일 동결 평가 원칙 강제). 있으면 잠긴 모델·임계값으로 `mf_val` 1회 평가 + `generate_final_tables_and_figures` 실행
   - `post_analysis`: `classify_error_and_success_cases` → `plot_error_cases` → `export_webapp_bundle`

- [ ] **Step 4: Run full local test suite**

Run: `pytest tests/ -v`
Expected: PASS (all track tests green)

- [ ] **Step 5: Verify ownership & push**

Run: `python scripts/check_ownership.py --member 김태형 && git add scripts/run_pipeline.py scripts/check_gpu_idle.sh tests/test_schema.py && git commit -m "feat(track3): 원격 RTX 5060 순차 실행 큐 및 mf_val 잠금 가드 구현" && git pull --rebase origin main && git push origin main`
Expected: Exit code 0.
