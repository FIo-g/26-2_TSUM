# T-SUM Open-Source AV2 SOTA (`SIMPL`) Benchmark & Map-Free `M6-v2` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers-executing-plans` (selected via direct user request "바로 실행을 끝까지 해줘") with Ponytail (`full`) smallest-complete-change discipline. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Benchmark official pretrained `SIMPL` (IEEE RA-L 2024, HD-Map ON vs No-Map) on `mf_val` (`24,988` scenes, `tc=49`) against our map-free models, and build/validate a leak-free map-free `M6-v2` upgrade (world-frame stationary speed, neighbor flow, multi-scale curvature, causal EMA) with Phase-2 (`안 2`) extension seams intact.

**Architecture:** All new features (`src/tsum/features/past_features_v2.py`), causal temporal smoothing (`src/tsum/eval/temporal_smooth.py`), `M6-v2` training/dev-lock/freeze (`src/tsum/models/m6_v2.py`, `scripts/run_m6_v2.py`), and the pure-PyTorch `SIMPL` adapter (`src/tsum/sota/simpl_adapter.py`, `scripts/run_simpl_benchmark.py`) are additive, preserve all frozen `v1` outputs untouched, reuse existing `metrics_adapter`/`pr_curve`/`operating_point`/`webapp_export` helpers, and are verified locally via unit & mock E2E tests before remote RTX 5060 execution.

**Tech Stack:** Python 3.14, PyTorch 2.15.0+cu134, LightGBM 4.7, NumPy, SciPy, Pandas, PyArrow, Matplotlib, pytest; isolated `~/venvs/simpl` on `DESKTOP-OOGAA4B`.

**Spec:** [2026-12-17-tsum-sota-benchmark-and-m6v2-design.md](../specs/2026-12-17-tsum-sota-benchmark-and-m6v2-design.md)

## Global Constraints

- Scope is strictly `26-2_TSUM`; read-only assets (`~/26-2_PBL`, `~/pbl_data`, `~/venvs/bevtraj`, `~/venvs/tsum`, `/Users/taehyeong/Documents/GitHub/pbl`) must never be modified.
- `SIMPL` runs only in isolated `~/venvs/simpl` and `~/tsum_data/sota/simpl/` with 1-line `from fractions import gcd` → `from math import gcd` patch in the cloned repo.
- Strict causality: all past v2 features, EMA smoothing, and `SIMPL` cut-in alarm ego frames use zero future ground truth (`≤ tc` only; `SIMPL` uses its own predicted `AV` trajectory for causal ego frame).
- Zero `mf_val` leakage: all `M5-v2`/`M6-B-v2` hyperparameter, weighting, `ema_alpha`, threshold, and Platt selections occur exclusively on `train-fit`/`train-dev`, locked to `eval/dev_selection_lock_v2.json` before a single `mf_val` evaluation.
- Preserve all `v1` frozen artifacts (`dev_selection_lock.json`, `val_freeze_summary.json`, `error_taxonomy.csv`, `results/figures/cases/`).
- Every output table/figure/doc carries `Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0`.
- Commit guard: `python scripts/check_ownership.py --member 김태형 --owner-integration` and `pytest tests/ -v` must pass; `.tar`, `.ckpt`, `.npy`, `.parquet`, `bundle.json` never committed. `AGENTS.md` and `CLAUDE.md` must remain byte-identical.

## Review Focus

1. **Future-frame leakage in `past_features_v2.py` & `temporal_smooth.py`**: perturbing `rel_xy[:, :, tc+1:]`, `ego_pose[:, tc+1:]`, or `prob[t > tc]` must produce bit-identical outputs at `tc`. (Pinned in Task 2 tests.)
2. **Stationary vehicle on sharp curve (`v_abs_10 ≈ 0` while `v_ego > 10 m/s, kappa != 0`)**: ego-relative `(x, y)` sweeps inward, yet world-frame `v_abs_10` and `net_disp_world_10` must stay near `0.0` (not falsely equal `v_ego`). (Pinned in Task 2 tests.)
3. **Empty / single-actor `No-Map` edge case in `SIMPL` forward**: `lanes` shape `(0, 10, 16)` must bypass `LaneNet`/`proj_lane` cleanly without `adaptive_max_pool1d` or `squeeze()` shape errors, and single-lane (`N_lane=1`) must preserve 2D `(1, 128)` tensor shape. (Pinned in Task 4 tests.)
4. **Coordinate inverse-transform round-trip & AV-heading zero-speed fallback in `simpl_adapter.py`**: city → scene → actor → inverse → city must match to `1e-4 m`, and a stopped `AV` (`speed < 0.5 m/s`) must retain `h(tc)` without NaN headings. (Pinned in Task 4 tests.)
5. **Independent `train-dev` tuning, `lead_mean ≥ 1.35 s` hard gate, and `dev_selection_lock_v2.json` guard**: `M6-v2` evaluation must refuse to run `mf_val` without a valid `dev_selection_lock_v2.json`, and an `alpha` whose EMA drops `lead_mean < 1.35 s` must be rejected even if its `PR-AUC_env` is slightly higher. (Pinned in Task 3 tests.)

---

### Task 1: Governance Contracts, Schema Constants, and Ownership Guard

**Files:**
- Modify: `AGENTS.md`, `CLAUDE.md` (byte-identical)
- Modify: `src/tsum/schema.py`
- Modify: `scripts/check_ownership.py`
- Create: `src/tsum/sota/__init__.py`
- Test: `tests/test_schema.py`

**Interfaces:**
- Produces in `src/tsum/schema.py`:
  - `PAST_V2_EXTRA_COLS: tuple[str, ...]` (17 exact column names from Spec §5-2)
  - `PAST_V2_FEATURE_COLS: tuple[str, ...] = (*PAST_FEATURE_COLS, *PAST_V2_EXTRA_COLS)` (43 cols)
  - `validate_dev_selection_lock_v2(data: dict[str, Any]) -> dict[str, Any]`
  - Updated `TRACK_OWNERSHIP` registering `src/tsum/sota/__init__.py`, `src/tsum/sota/simpl_adapter.py`, `src/tsum/features/past_features_v2.py`, `src/tsum/eval/temporal_smooth.py`, `src/tsum/models/m6_v2.py`, `scripts/setup_simpl_env.sh`, `scripts/run_simpl_benchmark.py`, `scripts/run_m6_v2.py`, `tests/test_simpl_benchmark.py`, `tests/test_m6_v2.py`, `results/tables/opensource_*`, `results/tables/stationary_fp_audit.*`, `results/figures/opensource_*`, `results/figures/cases_v2/`.
- Produces in `scripts/check_ownership.py`: `.tar` added to `_FORBIDDEN_SUFFIXES`.

- [ ] **Step 1: Add failing schema/ownership tests to `tests/test_schema.py`** (`test_past_v2_cols_and_tar_forbidden` checking 17 extra cols, 43 total, `.tar` rejected by `check_ownership.py`, and `AGENTS.md == CLAUDE.md`).
- [ ] **Step 2: Run `pytest tests/test_schema.py -v` and verify FAIL**.
- [ ] **Step 3: Update `src/tsum/schema.py`, `scripts/check_ownership.py`, `src/tsum/sota/__init__.py`, `AGENTS.md`, and `CLAUDE.md`** (update owner-integration date window to `2026-12-21` pre-presentation final consolidation; keep `AGENTS.md` and `CLAUDE.md` byte-identical).
- [ ] **Step 4: Run `pytest tests/test_schema.py -v` and `python scripts/check_ownership.py --member 김태형 --owner-integration`** → Expected PASS.

---

### Task 2: Map-Free `past_features_v2.py` (17 New Causal Features) & `temporal_smooth.py`

**Files:**
- Create: `src/tsum/features/past_features_v2.py`
- Create: `src/tsum/eval/temporal_smooth.py`
- Test: `tests/test_m6_v2.py`

**Interfaces:**
- Consumes: `src/tsum/features/curvature.py` (`estimate_ego_kinematics_shard`, `to_curved_lateral`), `src/tsum/features/past_features.py` (`build_past_feature_table`), `src/tsum/schema.py` (`PAST_V2_EXTRA_COLS`, `PAST_V2_FEATURE_COLS`, `bev_obs_mask`, `roi_mask`, `KEY_COLS`, `HZ`).
- Produces:
  - `extract_past_v2_extra_shard(shard_path: Path, keep_idx: np.ndarray) -> pd.DataFrame` returning `[*KEY_COLS, *PAST_V2_EXTRA_COLS]` (all finite `float32`).
  - `build_past_v2_feature_table(shard_path: Path, index_rows: np.ndarray, out_parquet: Path, *, existing_v1_parquet: Path | None = None, roi_cfg: dict[str, Any] | None = None) -> Path` writing 43-col `[*KEY_COLS, *PAST_V2_FEATURE_COLS]` Parquet (reusing existing v1 parquet if aligned to avoid recomputing the 26 v1 cols!).
  - `apply_causal_ema(prob_df: pd.DataFrame, alpha: float, prob_col: str = "prob") -> pd.DataFrame` returning a copy with strictly causal per-`(seq_id, track_id)` EMA resetting on timestep gaps `dt > 1` (no-op when `alpha >= 1.0`).

- [ ] **Step 1: Write failing tests in `tests/test_m6_v2.py`**:
  - `test_past_v2_strict_causality_and_stationary_on_curve`: verifies future `rel_xy[:, :, tc+1:]`/`ego_pose[:, tc+1:]` perturbation leaves all 17 extra cols bit-identical; verifies parked vehicle (`wx, wy` constant while ego turns sharply) yields `v_abs_10 < 0.05` and `net_disp_world_10 < 0.05`.
  - `test_past_v2_neighbor_flow_separates_curve_platoon_vs_cutin`: verifies 3 moving neighbors curving together yield `target_vs_nbr_vy_app_10 ≈ 0` for a curve-follower and `> 0.5 m/s` for a cutting-in car, plus finite fallback when `nbr_count_moving == 0`.
  - `test_causal_ema_resets_on_gaps_and_is_causal`: verifies `alpha=1.0` identity, `alpha=0.5` recursion, gap reset (`t=10, 11, 15`), and future-row invariance.
- [ ] **Step 2: Run `pytest tests/test_m6_v2.py -v` and verify FAIL**.
- [ ] **Step 3: Implement `src/tsum/features/past_features_v2.py` and `src/tsum/eval/temporal_smooth.py`** (vectorized per-shard world-coordinate reconstruction for all valid vehicles `(S, A, T)` in chunks so neighbor flow is O(1) lookup per `(row, tc)` with zero nested Python loops over millions of rows!).
- [ ] **Step 4: Run `pytest tests/test_m6_v2.py -v`** → Expected PASS.

---

### Task 3: `M6-v2` Training, Independent `train-dev` Lock, Single-Shot `mf_val` Freeze, Stationary Audit & CLI

**Files:**
- Create: `src/tsum/models/m6_v2.py`
- Create: `scripts/run_m6_v2.py`
- Test: `tests/test_m6_v2.py`

**Interfaces:**
- Consumes: `src/tsum/models/m5_lgbm.py` (`_load_fit_label_maps`, `_assert_disjoint_fit_dev`, `_normalize_series`), `src/tsum/eval/temporal_smooth.py` (`apply_causal_ema`), `src/tsum/eval/pr_curve.py` (`compute_episode_pr_curve`), `src/tsum/eval/operating_point.py` (`_pick_operating_points`, `fit_platt_calibrator`, `evaluate_model_subsets`, `generate_final_tables_and_figures`, `_write_table_pair`), `src/tsum/eval/error_taxonomy.py`, `src/tsum/eval/case_plots.py`, `src/tsum/webapp_export.py`.
- Produces in `src/tsum/models/m6_v2.py`:
  - `sample_train_fit_rows_v2(fit_df, labels_csv, hardneg_csv, *, regime: str, seed: int) -> tuple[pd.DataFrame, np.ndarray]` supporting `"A"` (`neg_ratio=20`, weight `1.0`) and `"B"` (`neg_ratio=30`, curve pos/HN `2.0`, curve/stationary neg `1.5`), with `(seq_id, is_curve, is_stationary)` negative stratification.
  - `train_lgbm_v2_3seed(fit_df, labels_fit_csv, hardneg_fit_csv, dev_df, val_df, feature_cols, out_dir, *, regime: str, num_leaves: int, seeds=(0, 1, 2)) -> dict[str, Any]` (20% `seq_id`-disjoint internal early stopping `early_stopping(50)`, `n_estimators=1000`, `min_child_samples=50`, mean probability across 3 seeds).
  - `tune_and_lock_v2_on_dev(fit_df, dev_df, val_df, labels_fit_csv, hardneg_fit_csv, labels_dev_csv, exclude_dev_csvs, hardneg_dev_csv, dev_shard_path, sehyun_dir, dev_m3_recall, v1_m6_dev_pr_auc, runs_root, out_lock_json, *, seeds=(0, 1, 2)) -> dict[str, Any]` independently tuning `m5_v2`, `m6b_v2`, `m6b_v2_no_oof` across 12 configs with `lead_mean >= 1.35` hard gate (`alpha=1.0` fallback) and `promotion_passed = (m6b_v2_dev_auc > v1_m6_dev_pr_auc) and (m6b_v2_dev_auc >= m5_v2_dev_auc)`.
  - `audit_stationary_fp(alarm_dfs: dict[str, pd.DataFrame], past_v2_val_df: pd.DataFrame, labels_val_csv: Path, exclude_val_csvs: list[Path], sehyun_dir: Path, *, speed_thresh_mps: float = 0.5) -> pd.DataFrame` counting frame & episode FPs on `v_abs_10 < 0.5 m/s` vehicles.
- Produces in `scripts/run_m6_v2.py`: CLI stages `extract_v2`, `train_dev_v2`, `val_freeze_v2`, `post_v2`, `all` (strictly refusing `val_freeze_v2` unless `dev_selection_lock_v2.json` validates, preserving all `v1` files, appending `v2` rows to `model_*.{csv,md}`, writing `stationary_fp_audit.{csv,md}`, and conditionally updating `webapp/bundle.json` + `error_*_v2.csv` + `cases_v2/` when `promotion_passed=True`).

- [ ] **Step 1: Add failing tests to `tests/test_m6_v2.py`**:
  - `test_sampler_v2_regime_weights_and_stationary_stratification`
  - `test_ema_lead_time_hard_gate_rejects_laggy_alpha`
  - `test_run_m6_v2_blocks_val_freeze_without_lock_and_mock_e2e` (runs full mock `extract_v2 → train_dev_v2 → val_freeze_v2 → post_v2` on `make_mock_workspace`, checking `dev_selection_lock_v2.json`, `stationary_fp_audit.csv`, and zero modification of v1 `dev_selection_lock.json`).
- [ ] **Step 2: Run `pytest tests/test_m6_v2.py -v` and verify FAIL**.
- [ ] **Step 3: Implement `src/tsum/models/m6_v2.py` and `scripts/run_m6_v2.py`**.
- [ ] **Step 4: Run `pytest tests/test_m6_v2.py -v`** → Expected PASS.

---

### Task 4: Open-Source AV2 SOTA (`SIMPL`) Pure-PyTorch Adapter, Benchmark CLI & Isolation Script

**Files:**
- Create: `src/tsum/sota/simpl_adapter.py`
- Create: `scripts/setup_simpl_env.sh`
- Create: `scripts/run_simpl_benchmark.py`
- Test: `tests/test_simpl_benchmark.py`

**Interfaces:**
- Consumes: `src/tsum/models/m4_rule.py` (`load_sehyun_modules`, `normalize_id`), `src/tsum/eval/operating_point.py` (`_write_table_pair`, `_use_korean_font`), `src/tsum/schema.py` (`AV2_ATTRIBUTION`, `BEV_X_MIN`, `BEV_X_MAX`, `BEV_Y_ABS`, `ROI_X_MIN`, `ROI_X_MAX`, `ROI_Y_ABS`, `CURVE_STEPS`, `CURVE_DEG`, `LABEL_FRAMES`, `OBS_STEPS`, `PRED_STEPS`).
- Produces in `src/tsum/sota/simpl_adapter.py`:
  - `preprocess_av2_scenario_for_simpl(scen_dir: Path, seq_id: str, *, tc: int = 49, required_track_ids: set[str] | None = None, include_map: bool = True) -> dict[str, Any]` (pure NumPy/Pandas/JSON reader — zero `av2`/`shapely` runtime breakage on Python 3.14 — computing exact `SIMPL` 14-dim actor features `[N_a, 14, 48]`, 16-dim lane features `[N_l, 10, 16]` via arclength-interpolated 10-subsegment centerlines, and 5-dim RPE; guarantees every `required_track_ids` track is preserved).
  - `simpl_forward_flexible(model: Any, batch: dict[str, Any], *, no_map: bool = False) -> tuple[list[torch.Tensor], list[torch.Tensor]]` (handles `no_map=True` / `N_lane == 0` bypassing `lane_net`/`proj_lane`, and guards `N_lane == 1` / `N_tok == 1` `.squeeze()` bugs).
  - `invert_actor_trajs_to_city(reg_actor: np.ndarray, trajs_ctrs: np.ndarray, trajs_vecs: np.ndarray, orig_seq: np.ndarray, rot_seq: np.ndarray) -> np.ndarray`
  - `project_city_to_causal_av_ego_frame(target_city: np.ndarray, av_city_pred: np.ndarray, av_tc_xy: np.ndarray, av_tc_heading: float) -> np.ndarray` (speed `< 0.5 m/s` keeps `av_tc_heading`, zero future GT).
  - `run_simpl_inference(av2_val_dir: Path, cache_val_dir: Path, ckpt_path: Path, simpl_repo_dir: Path, out_dir: Path, *, eval_timesteps: Sequence[int] = (49,), map_mode: str = "both", batch_size: int = 32, device: str = "cuda", limit_seqs: int | None = None) -> dict[str, Path]` (supports `eval_timesteps=range(49, 110)` seamlessly for weekend Phase 2!).
  - `evaluate_simpl_benchmark(...) -> dict[str, Path]` writing `opensource_traj_comparison.{csv,md}` (ROI & full BEV, straight/curve, `E2` 1-seed mean±std + 3-seed mean + `CV` + `SIMPL HD-Map/No-Map` `Top-1/min_6`), `opensource_alarm_tc49.{csv,md}` (full `alarm_val` `tc=49` universe, both un-gated & `+ROI`, `Top-1+규칙` & `K=6 확률합` & `GT-Ego Ref`, alongside `M1/M2/M3/M3+ROI/M5/M6/M5-v2/M6-v2/Oracle`), `opensource_system_comparison.{csv,md}` (5 transparent rows + GPU & End-to-End ms/scene + `t_cross` coverage), and `results/figures/opensource_comparison.png`.
- Produces in `scripts/setup_simpl_env.sh`: idempotent desktop setup creating `~/venvs/simpl`, cloning `HKUST-Aerial-Robotics/SIMPL` into `~/tsum_data/sota/simpl/repo`, patching `from fractions import gcd` → `from math import gcd`, and verifying `saved_models/simpl_av2_bezier_ckpt-fix.tar`.

- [ ] **Step 1: Write failing tests in `tests/test_simpl_benchmark.py`**:
  - `test_coordinate_inverse_roundtrip_and_stopped_av_heading`
  - `test_preprocess_preserves_required_roi_tracks_and_lane_graph_shape`
  - `test_simpl_forward_flexible_handles_nomap_zero_lanes_and_single_lane`
  - `test_evaluate_simpl_benchmark_mock_e2e_generates_tables_and_figure`
- [ ] **Step 2: Run `pytest tests/test_simpl_benchmark.py -v` and verify FAIL**.
- [ ] **Step 3: Implement `src/tsum/sota/simpl_adapter.py`, `scripts/setup_simpl_env.sh`, and `scripts/run_simpl_benchmark.py`**.
- [ ] **Step 4: Run full local suite `pytest tests/ -v` and `python scripts/check_ownership.py --member 김태형 --owner-integration`** → Expected ALL PASS.
- [ ] **Step 5: Commit local code & plan (`git push origin main`)** so desktop pulls clean HEAD.

---

### Task 5: Desktop RTX 5060 Execution — `M6-v2` Full Training, `train-dev` Lock, Single-Shot `mf_val` Freeze

**Files / Remote Paths:**
- Remote execution on `DESKTOP-OOGAA4B` (`~/26-2_TSUM`, `~/venvs/tsum`, `~/tsum_data`)
- Outputs synced back to Mac `results/tables/`, `results/figures/`, and (if promoted) `webapp/bundle.json`.

- [ ] **Step 1: Sync desktop `~/26-2_TSUM` to `origin/main` and run `pytest tests/ -v` on desktop**.
- [ ] **Step 2: Run `scripts/run_m6_v2.py --stage all`** (extracts 17 new v2 features for `train-0..3` & `val`, tunes `M5-v2`/`M6-B-v2`/`M6-B-v2 (no OOF)` strictly on `train-dev`, locks `dev_selection_lock_v2.json`, executes single-shot `val_freeze_v2`, runs `stationary_fp_audit`, and conditionally exports promoted `webapp_bundle.json` + `cases_v2`).
- [ ] **Step 3: Verify `dev_selection_lock_v2.json`, `val_freeze_v2_summary.json`, and `stationary_fp_audit.csv`** (confirm zero leakage, finite metrics, `a > 0` Platt, and `v1` files untouched).

---

### Task 6: Desktop RTX 5060 Execution — `SIMPL` Provisioning & Full `mf_val` (24,988-Scene) Benchmark

**Files / Remote Paths:**
- Remote setup: `bash scripts/setup_simpl_env.sh` → `~/venvs/simpl` & `~/tsum_data/sota/simpl/repo`
- Remote benchmark: `scripts/run_simpl_benchmark.py` (`eval_timesteps=[49]`, `map_mode="both"`)
- Outputs synced back to Mac `results/tables/opensource_*.{csv,md}` and `results/figures/opensource_comparison.png`.

- [ ] **Step 1: Run `bash scripts/setup_simpl_env.sh` on desktop and verify checkpoint loads on RTX 5060 CUDA**.
- [ ] **Step 2: Smoke-test `scripts/run_simpl_benchmark.py --limit-seqs 32`** to verify exact AV2 coordinate alignment (confirm `SIMPL HD-Map minFDE6` is in realistic ~0.8–1.5 m range, NOT off by rotation/translation!).
- [ ] **Step 3: Run full `24,988`-scene `SIMPL` HD-Map ON + No-Map inference & evaluation** (including GPU forward & End-to-End latency benchmark and `tc=49` alarm comparison against `M1`..`M6-v2` + `Oracle`).
- [ ] **Step 4: Sync all generated tables, figures, and (if promoted) `webapp/bundle.json` back to Mac**.

---

### Task 7: Final Briefing Update, Full Verification, Commit & Push

**Files:**
- Modify: `docs/final-presentation-briefing.md`
- Verify: `results/tables/*`, `results/figures/*`, `webapp/bundle.json` (gitignored, smoke-tested if updated)

- [ ] **Step 1: Update `docs/final-presentation-briefing.md`** with verified `SIMPL (HD-Map vs No-Map)` tables, `M6-v2` results (honestly reflecting `promotion_passed`), `stationary_fp_audit`, and weekend Phase-2 readiness note (all with AV2 attribution).
- [ ] **Step 2: Run full verification**: `pytest tests/ -v`, `python scripts/check_ownership.py --member 김태형 --owner-integration`, verify `cmp -s AGENTS.md CLAUDE.md`, check `git status` for zero forbidden binaries/CSVs.
- [ ] **Step 3: Commit & push to `origin/main` and sync desktop (`git fetch origin && git reset --hard origin/main`)**.
