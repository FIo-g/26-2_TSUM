# T-SUM `pbl` 통합 · 전수 감사 결함 수정 · 전면 일괄 완주 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans (or `/swarm` Neon coordinator + 4 Hydrogen workers) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resolve all 9 audit defects, integrate `pbl` research narrative & CARLA 2-stage alert UX (`Op-HighRecall` 예고 / `Op-Balanced` 확정), implement Tracks 1–5 end-to-end, execute the single-shot RTX 5060 `mf_val` freeze before `2026-12-16`, and deliver the offline 40-scenario webapp bundle and mentee presentation briefing.

**Architecture:** Phase 0 (Neon) freezes shared governance (`--owner-integration`), `schema.py` contracts (`velocity_x/y`, `CURVE_STEPS=49`, `KAPPA_ABS_MAX=0.05`, `dev_selection_lock.json` schema), `setup_desktop_env.sh`, and `.gitignore`. Phase 1 fans out 4 disjoint workers (Hydrogen `H1–H4`) implementing Track 1 labels/taxonomy, Track 2 curvature/past/E2/M4/M6-A, Track 4 M5/M6-B/vectorized `PR-AUC_env`/Platt/bootstrap CI/tables, and Track 5 2-stage webapp/case-plots + doc sync. Phase 2 (Neon) refactors `scripts/run_pipeline.py` for contract alignment, RAM streaming, and complete 11-model × 5-subset `val_freeze`, followed by Phase 3 desktop preflight, sequential RTX 5060 execution, and mentee presentation handover.

**Tech Stack:** Python 3.14.4, PyTorch 2.15.0+cu134, Lightning 2.6.6, LightGBM, scikit-learn, pandas, pyarrow, numpy, scipy, matplotlib, pytest, HTML5 Canvas / vanilla JS.

**Spec:** [2026-12-13-tsum-pbl-integration-and-full-execution-design.md](../specs/2026-12-13-tsum-pbl-integration-and-full-execution-design.md) (amending [2026-12-09-cutin-false-alarm-reduction-design.md](../specs/2026-12-09-cutin-false-alarm-reduction-design.md)).

## Global Constraints

- **Deadlines:** Experiment freeze `2026-12-16`, final mentee presentation `2026-12-22`.
- **Read-Only Assets:** Never modify `~/26-2_PBL`, `~/pbl_data`, `~/venvs/bevtraj`, or `/Users/taehyeong/Documents/GitHub/pbl`. Isolate outputs to `~/tsum_data` and venv to `~/venvs/tsum`. Run at most 1 GPU job at a time.
- **Governance & Ownership:** Keep `AGENTS.md` == `CLAUDE.md` byte-for-byte as regular files and keep `TRACK_OWNERSHIP` 5-track mapping disjoint. Add owner integration mode (`--member 김태형 --owner-integration`) while unconditionally blocking `.npy`, `.npz`, `.parquet`, `.ckpt`, `.pkl`, `.pt`, `.pth`, `.txt`, `.mp4`, `data/`, `tsum_data/`, root `labels/`, non-`results/tables/` `.csv`, `*_bundle.json`, and `..` path traversal. No workload percentages or member priority rankings in code/docs/commits.
- **Frozen Domain Constants:** AV2 MF `10 Hz`, `OBS_STEPS=20`, `PRED_STEPS=30`, `LABEL_FRAMES=25`, `STAY_FRAMES=10`, `LANE_WIDTH=3.5`, `T_CROSS_MAIN_MIN=44`, `T_CROSS_MAIN_MAX=99`, `T_CROSS_ALL_MIN=25`, `CURVE_STEPS=49` (`4.9 s`), `CURVE_DEG=5.0`, `KAPPA_ABS_MAX=0.05` (`R_min=20 m`), `ROI=(0.0, 35.0, 8.0)`, BEV `obs_mask=(0.0, 50.0, 15.0)`.
- **Index Convention:** PBL `alarm_pred.py` `index.npy` is `(row, t0, slot)` (`tc = t0 + 19`). All T-SUM internal tables/functions use `(row, tc, slot)` (`tc ∈ [19, 109]`, `t0 = tc - 19`).
- **Anti-Leakage & Causality:** Fit on `train-0..2` (`train-fit`), tune/select/lock on `train-3` (`train-dev`, `main` excludes applied), evaluate `mf_val` (`5,236,156` non-fragment windows, `176` main cut-ins) **once** after `dev_selection_lock.json` exists. Curvature/past features read only `ego_pose[:tc+1]`. Never adjust ROI using `mf_val`.
- **Attribution & License:** Every figure, table note, webapp page, and briefing must carry `"Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0"`.

## Review Focus

1. **Curvature future-pose leakage & sharp-curve discontinuity:** Mutating `ego_pose[tc+1:]` must yield bit-identical `kappa`/`y_curv`, and `to_curved_lateral(x, y, 0.05)` across `x ∈ [0, 35]` must be `C^∞` smooth with zero step jump → pinned in Task 3 (`test_curvature_causal_and_smooth_across_roi`).
2. **Non-monotonic calibration flipping locked alarms:** `fit_platt_calibrator` must enforce `a > 0` so `(apply_platt(p, cal) >= apply_platt(tau, cal))` equals `(p >= tau)` elementwise and `val_*_prob.parquet` stays raw → pinned in Task 5 (`test_platt_calibrator_is_strictly_monotonic_and_alarm_preserving`).
3. **Vectorized `PR-AUC_env` sweep drifting from `sehyun_1130/metrics.py`:** Across active thresholds, empty alarms (`n_ep=0`), non-monotonic precision, hard-negative overlaps, and excluded tracks, vectorized metrics must match `metrics.py::evaluate()` exactly → pinned in Task 5 (`test_fast_pr_sweep_matches_sehyun_metrics_exactly`).
4. **`index.npy` off-by-19 `min(initial=0)` bug & silent `M3+ROI` fallback:** `_build_val_eval_keys` must add `OBS_STEPS - 1` unconditionally even when `t0.min() > 0`, and `_run_post_analysis` must fail rather than fall back to `alarm_m3_roi.csv` when `alarm_m3_s0.csv` is missing → pinned in Task 7 (`test_val_eval_keys_t0_conversion_and_no_m3_roi_fallback`).
5. **Webapp hiding threshold lines when `pred.alarm` is present & dropping `t_cross ∈ [90, 99]`:** Exported bundle with both `prob` and `alarm` + dual `thresholds` must keep `t_cross=95` scenarios and render both `Op-HighRecall` and `Op-Balanced` lines in `app.js` → pinned in Task 6 (`test_webapp_dual_thresholds_and_late_tcross_support`).

---

## File Structure & Phase Ownership

| Task | Phase / Model | Files (Create / Modify) | Responsibility |
|---|---|---|---|
| **Task 1** | Phase 0 — Neon | `AGENTS.md`, `CLAUDE.md`, `scripts/check_ownership.py`, `src/tsum/schema.py`, `scripts/setup_desktop_env.sh`, `.gitignore`, `tests/test_schema.py` | Owner integration mode, frozen v2 schema/constants, mock `velocity_x/y`, desktop pip fix, bundle `.gitignore` |
| **Task 2** | Phase 1-H1 — Hydrogen | `src/tsum/labels/{extract.py,split.py}`, `src/tsum/eval/error_taxonomy.py`, `tests/test_labels.py` | `extract_labels.py` parity, `hard_negatives` + fallback, event-level ROI gate, 49-step curve error taxonomy |
| **Task 3** | Phase 1-H2 — Hydrogen | `src/tsum/features/curvature.py`, `src/tsum/models/m4_rule.py`, `tests/test_curvature.py` | Causal `|kappa|<=0.05` smooth arc, per-seed `M3`/`M3+ROI`/`M4`/`M4+ROI` + `M1`/`M2`/`Oracle`/`Oracle+y_curv` |
| **Task 4** | Phase 1-H2 — Hydrogen | `src/tsum/features/{past_features.py,e2_features.py}`, `src/tsum/models/m6_mlp.py`, `tests/test_{past_features,e2_features}.py` | 26 past features, Frozen E2 16 features + 192d `s0` emb + `train-3` M3, memory-safe `M6-A` 3-fold OOF MLP |
| **Task 5** | Phase 1-H3 — Hydrogen | `src/tsum/models/{m5_lgbm.py,m6_stack.py}`, `src/tsum/eval/{metrics_adapter.py,pr_curve.py,operating_point.py}`, `tests/test_eval.py` | `M5`/`M6-B` LightGBM, vectorized `PR-AUC_env`, strict monotonic Platt (`a>0`), bootstrap CI, 5-subset eval, tables/charts |
| **Task 6** | Phase 1-H4 — Hydrogen | `src/tsum/webapp_export.py`, `src/tsum/eval/case_plots.py`, `webapp/{app.js,index.html,style.css}`, `tests/test_webapp_export.py`, `docs/superpowers/specs/2026-12-09-cutin-false-alarm-reduction-design.md` | 40-first export optimization, dual-threshold UX (`Op-HighRecall`/`Op-Balanced`), `app.js:79` fix, `case_plots.py` fixes, doc sync |
| **Task 7** | Phase 2 — Neon | `scripts/run_pipeline.py`, `tests/test_schema.py` | Full pipeline refactor: expanded `resolved_cfg`, RAM streaming, complete 11-model × 5-subset `val_freeze`, clean `M3` `s0` lookup, E2E Mock test |
| **Task 8** | Phase 3 — Neon | Desktop `~/venvs/tsum`, `~/tsum_data`, `results/tables/*`, `results/figures/*` | SSH preflight (`어려운음성목록.csv` & PBL paths), RTX 5060 sequential run, single-shot `val_freeze`, sync deliverables |
| **Task 9** | Phase 3 — Neon + Hydrogen | `docs/final-presentation-briefing.md` | 3-stage `pbl`→PBL→T-SUM narrative, frozen results/CI, CARLA+webapp demo guide, Q&A & backup roles, final verification |

---

### Task 1: Governance Owner-Integration Mode, Frozen v2 Contracts (`schema.py`), Env & `.gitignore` Fixes [Phase 0 — Neon]

**Files:**
- Modify: `AGENTS.md`, `CLAUDE.md`, `scripts/check_ownership.py`, `src/tsum/schema.py`, `scripts/setup_desktop_env.sh`, `.gitignore`
- Test: `tests/test_schema.py`

**Interfaces:**
- Consumes: Existing `src/tsum/schema.py`, `scripts/check_ownership.py`
- Produces:
  - `src/tsum/schema.py`: adds `CURVE_STEPS = 49`, `CURVE_DEG = 5.0`, `KAPPA_ABS_MAX = 0.05`, `BEV_X_MIN = 0.0`, `BEV_X_MAX = 50.0`, `BEV_Y_ABS = 15.0`, `LOCK_REQUIRED_KEYS = ("selected_m6", "target_high_recall", "dev_m3_recall", "pr_auc_env", "thresholds", "platt_calibrators")`, `validate_dev_selection_lock(data: dict[str, Any]) -> dict[str, Any]`, backward-compatible `roi_mask(x_tc, y_tc, valid_tc, *, x_min=ROI_X_MIN, x_max=ROI_X_MAX, y_abs=ROI_Y_ABS) -> np.ndarray`, `bev_obs_mask(xy, valid) -> np.ndarray`; updates `_write_av2_scenario` to include finite `velocity_x` and `velocity_y` columns (`np.gradient * HZ`).
  - `scripts/check_ownership.py`: adds `--owner-integration` flag (valid only for `--member 김태형`; allows union of `TRACK_OWNERSHIP` + `docs/superpowers/` + `docs/final-presentation-briefing.md` while rejecting `_is_forbidden()` including `.mp4` / `*_bundle.json` and any `..` path segment).

- [ ] **Step 1: Write failing tests in `tests/test_schema.py`**

```python
def test_owner_integration_mode_and_path_traversal_block():
    root = Path(__file__).resolve().parents[1]
    guard = str(root / "scripts/check_ownership.py")
    ok = subprocess.run(
        [sys.executable, guard, "--member", "김태형", "--owner-integration",
         "--paths", "src/tsum/labels/extract.py", "src/tsum/models/m5_lgbm.py",
         "webapp/app.js", "docs/superpowers/plans/2026-12-13-tsum-pbl-integration-and-full-execution-plan.md"],
        capture_output=True, text=True,
    )
    assert ok.returncode == 0
    non_owner = subprocess.run(
        [sys.executable, guard, "--member", "김영진", "--owner-integration",
         "--paths", "src/tsum/models/m5_lgbm.py"],
        capture_output=True, text=True,
    )
    assert non_owner.returncode == 1
    for bad_path in (
        "results/figures/cases/../../evil.py",
        "webapp/webapp_bundle.json",
        "results/figures/cases/demo.mp4",
    ):
        bad = subprocess.run(
            [sys.executable, guard, "--member", "김태형", "--owner-integration", "--paths", bad_path],
            capture_output=True, text=True,
        )
        assert bad.returncode == 1


def test_v2_schema_constants_mock_velocities_and_lock_validator(tmp_path):
    from tsum.schema import CURVE_DEG, CURVE_STEPS, KAPPA_ABS_MAX, LOCK_REQUIRED_KEYS, validate_dev_selection_lock
    assert (CURVE_STEPS, CURVE_DEG, KAPPA_ABS_MAX) == (49, 5.0, 0.05)
    assert "platt_calibrators" in LOCK_REQUIRED_KEYS
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    pq = pd.read_parquet(ws["av2_val"] / ws["cutin_seq_id"] / f"scenario_{ws['cutin_seq_id']}.parquet")
    assert {"velocity_x", "velocity_y"}.issubset(pq.columns)
    assert np.isfinite(pq[["velocity_x", "velocity_y"]].to_numpy()).all()
    valid_lock = {
        "selected_m6": "m6b", "target_high_recall": 0.85, "dev_m3_recall": 0.84,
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
    assert "*_bundle.json" in gi
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_schema.py -v`
Expected: FAIL (missing `--owner-integration`, `CURVE_STEPS`, `velocity_x/y`, `--extra-index-url`).

- [ ] **Step 3: Implement Task 1 changes**

1. `AGENTS.md` and `CLAUDE.md` (identical bytes): add Section 2 subsection documenting `--owner-integration` exception for 김태형 during `12/16` freeze consolidation while preserving the disjoint 5-track table and forbidden-file rules.
2. `scripts/check_ownership.py`: reject `..` in `PurePosixPath(path).parts`, add `.mp4` to `_FORBIDDEN_SUFFIXES` and block `*_bundle.json` / `bundle.json` in `_is_forbidden`, add `--owner-integration` allowed only when `args.member == "김태형"`.
3. `src/tsum/schema.py`: add constants, `bev_obs_mask`, keyword ROI bounds on `roi_mask`, `validate_dev_selection_lock` (verifying `selected_m6 in {"m6a", "m6b"}`, `0.80 <= target_high_recall <= 1.0`, `thresholds[selected_m6]` has finite `op_high_recall`/`op_balanced`, and every calibrator has `a > 0`), and add `velocity_x = np.gradient(px) * HZ` / `velocity_y = np.gradient(py) * HZ` in `_write_av2_scenario` (for both `"AV"` and actors).
4. `scripts/setup_desktop_env.sh`: switch line 29 to `--extra-index-url "$TORCH_INDEX_URL" torch`.
5. `.gitignore`: add `webapp_bundle.json` and `*_bundle.json`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_schema.py -v`
Expected: PASS (all tests green).

- [ ] **Step 5: Verify ownership & commit**

Run: `python scripts/check_ownership.py --member 김태형 --owner-integration && git add AGENTS.md CLAUDE.md scripts/check_ownership.py src/tsum/schema.py scripts/setup_desktop_env.sh .gitignore tests/test_schema.py docs/superpowers/specs/2026-12-13-tsum-pbl-integration-and-full-execution-design.md docs/superpowers/plans/2026-12-13-tsum-pbl-integration-and-full-execution-plan.md && git commit -m "feat(track3): v2 계약 동결, 오너 통합 모드 및 환경·Mock 정합 보강"`
Expected: Exit code 0.

---

### Task 2: Map-Based Label Extractor (`extract_labels.py` Parity), Event-Level ROI Gate, & Error Taxonomy [Phase 1-H1 — Hydrogen]

**Files:**
- Create: `src/tsum/labels/extract.py`, `src/tsum/labels/split.py`, `src/tsum/eval/error_taxonomy.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes: `tsum.schema` (`LABEL_COLS`, `HARDNEG_COLS`, `EXCLUDE_COLS`, `ERROR_TAXONOMY_COLS`, `ERROR_CASE_COLS`, `CURVE_STEPS`, `CURVE_DEG`, `T_CROSS_MAIN_MIN`, `T_CROSS_ALL_MIN`, `OBS_STEPS`, `LABEL_FRAMES`, `roi_mask`, `bev_obs_mask`, `validate_dataframe`), `sehyun_1130/{av2_lanes.py, rules.py}`
- Produces:
  - `extract_scenario_labels(parquet_path: Path, map_path: Path, sehyun_dir: Path) -> tuple[list[dict], list[dict], list[dict]]` (`label_rows`, `hardneg_rows`, `frag_rows`)
  - `extract_split_labels(av2_split_dir: Path, out_dir: Path, sehyun_dir: Path, workers: int = 16, seq_ids: list[str] | None = None) -> dict[str, Path]` (`{"labels", "hard_negatives", "exclude_early", "exclude_20m", "exclude_frag"}`)
  - `verify_val_parity(extracted_csv: Path, reference_csv: Path, *, min_score: float = 0.99, strict: bool = False, extracted_hardneg_csv: Path | None = None, reference_hardneg_csv: Path | None = None) -> dict[str, object]`
  - `check_roi_coverage(shard_path: Path, labels_csv: Path, out_json: Path, *, exclude_csvs: list[Path] | None = None, roi_cfg: dict | None = None, enforce: bool = True) -> dict[str, object]`
  - `build_train_fit_dev_splits(cache_root: Path, labels_dir: Path, out_dir: Path, *, roi_cfg: dict | None = None) -> dict[str, Path]` (`{"fit_seqs", "dev_seqs", "dev_exclude_early", "roi_coverage_report"}`)
  - `classify_error_and_success_cases(shard_path: Path, labels_csv: Path, hardneg_csv: Path, m3_alarm_csv: Path, m6_alarm_csv: Path, m6_prob_parquet: Path, out_tables_dir: Path, *, exclude_csvs: list[Path] | None = None, t_cross_min: int = T_CROSS_MAIN_MIN, exclude_fragments: bool = True) -> tuple[Path, Path]`

- [ ] **Step 1: Write failing tests in `tests/test_labels.py`**

```python
def test_extract_scenario_labels_uses_parquet_velocity_lat_s_raw_and_frag_tracking(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    seq_id = ws["cutin_seq_id"]
    p_path = ws["av2_val"] / seq_id / f"scenario_{seq_id}.parquet"
    m_path = ws["av2_val"] / seq_id / f"log_map_archive_{seq_id}.json"
    labels, hardnegs, frags = extract_scenario_labels(p_path, m_path, ws["sehyun_dir"])
    df_l = pd.DataFrame(labels, columns=LABEL_COLS)
    df_h = pd.DataFrame(hardnegs, columns=HARDNEG_COLS)
    assert (df_l["event_type"] == "cut_in").any()
    assert (df_h["reason"] == "crossing").any()


def test_verify_val_parity_gates_labels_and_crossing_while_logging_encroachment(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    ref_hn = tmp_path / "ref_hn.csv"
    ext_hn = tmp_path / "ext_hn.csv"
    pd.DataFrame([
        (ws["cutin_seq_id"], "v1", 48, "crossing", 15.0),
        (ws["hardneg_seq_id"], "v2", 55, "lane_encroachment", 14.0),
    ], columns=HARDNEG_COLS).to_csv(ref_hn, index=False)
    pd.DataFrame([
        (ws["cutin_seq_id"], "v1", 48, "crossing", 15.0),
    ], columns=HARDNEG_COLS).to_csv(ext_hn, index=False)
    res = verify_val_parity(
        ws["val_labels_csv"], ws["val_labels_csv"],
        min_score=0.99, strict=False,
        extracted_hardneg_csv=ext_hn, reference_hardneg_csv=ref_hn,
    )
    assert res["passed"] is True
    assert res["crossing_recall"] == pytest.approx(1.0)
    assert res["lane_encroachment_recall"] == pytest.approx(0.0)


def test_event_level_roi_gate_allows_early_overtaking_frames_but_fails_on_uncovered_event(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=4)
    out = build_train_fit_dev_splits(ws["cache_root"], ws["labels_train_dir"], tmp_path / "splits")
    fit_ids = set(out["fit_seqs"].read_text(encoding="utf-8").splitlines())
    dev_ids = set(out["dev_seqs"].read_text(encoding="utf-8").splitlines())
    assert fit_ids.isdisjoint(dev_ids)
    dev_early = pd.read_csv(out["dev_exclude_early"])
    assert len(dev_early) >= 1 and (dev_early["track_id"] == "early_cutin_veh").any()
    # Move cutin_veh outside ROI at all frames in val -> enforce=True must raise ValueError
    rel = np.load(ws["cache_val"] / "rel_xy.npy")
    rel[0, 0, :, 0] = 45.0
    np.save(ws["cache_val"] / "rel_xy.npy", rel)
    with pytest.raises(ValueError, match="ROI"):
        check_roi_coverage(ws["cache_val"], ws["val_labels_csv"], tmp_path / "cov.json", enforce=True)


def test_error_taxonomy_counts_blocked_fp_fn_and_uses_49_step_curve(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    m3_csv, m6_csv, m6_pq = tmp_path / "m3.csv", tmp_path / "m6.csv", tmp_path / "m6.parquet"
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
    tax_p, cases_p = classify_error_and_success_cases(
        ws["cache_val"], ws["val_labels_csv"], ws["val_hardneg_csv"],
        m3_csv, m6_csv, m6_pq, tmp_path / "tables", exclude_csvs=[],
    )
    tax = pd.read_csv(tax_p)
    cases = pd.read_csv(cases_p)
    assert tuple(tax.columns) == ERROR_TAXONOMY_COLS
    assert tuple(cases.columns) == ERROR_CASE_COLS
    assert int(tax.loc[tax["category"] == "hardneg_fp_blocked", "count"].sum()) >= 1
    assert int(tax.loc[tax["category"] == "missed_cutin_fn", "count"].sum()) >= 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_labels.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.labels.extract'`.

- [ ] **Step 3: Implement `extract.py`, `split.py`, and `error_taxonomy.py`**

1. `extract.py`: replicate `sehyun_rules/extract_labels.py` exact math (`speed = np.hypot(velocity_x, velocity_y)` with position-diff fallback only if columns absent; `opposite = np.where(np.isfinite(angle), angle, _angle_diff(h, ego_h)) > np.pi / 2`; `label_track(..., lat=s_raw, inter=on_inter)`). Record `frag_rows` for `object_category == 0` among all emitted `events` (`cut_in` + `cut_in_ambiguous`). Map `rejected` `crossing_traffic`/`crossed_through` → `crossing` and provide isolated helper `_detect_lane_encroachments(...)` for `lane_encroachment` (tuned on desktop preflight). In `verify_val_parity`, enforce `>= min_score` on `labels` and `crossing` subset, and report `lane_encroachment_recall`/`precision` separately as diagnostic fields.
2. `split.py`: `check_roi_coverage` computes event-level coverage (at least 1 BEV+ROI valid frame with `obs_count >= 10` in `[t_cross - 25, t_cross]`) and frame-level coverage, raising `ValueError("Positive cut_in event outside ROI gate")` when `enforce=True` and any non-fragment event has 0 ROI frames. `build_train_fit_dev_splits` verifies `train-0..2` vs `train-3` disjoint `seq_id`s, emits `dev_exclude_early.csv` (`t_cross_idx < 44`), and calls `check_roi_coverage(..., enforce=True)` on `train-0..3`.
3. `error_taxonomy.py`: classify `curve` using `CURVE_STEPS = 49` (`heading[:, 49:] - heading[:, :-49]`, `>= 5.0°`) matching `alarm_score.py:155`; filter `exclude_csvs`, `t_cross_min`, and `object_category == 0` when `exclude_fragments=True`; aggregate the 5 categories (`curve_fp_blocked`, `hardneg_fp_blocked`, `missed_cutin_fn`, `remaining_fp_curve`, `remaining_fp_straight`) and write `error_taxonomy.csv` + `error_cases.csv`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_labels.py -v`
Expected: PASS.

- [ ] **Step 5: Verify ownership & commit**

Run: `python scripts/check_ownership.py --member 김태형 --owner-integration && git add src/tsum/labels/ src/tsum/eval/error_taxonomy.py tests/test_labels.py && git commit -m "feat(track1): 원본 정합 라벨 추출, 사건 단위 ROI 게이트 및 오류 유형 집계 구현"`
Expected: Exit code 0.

---

### Task 3: Smooth Causal Curvature (`|kappa| <= 0.05`) & Per-Seed `M1`/`M2`/`M3`/`M4`/`Oracle` Module [Phase 1-H2a — Hydrogen]

**Files:**
- Create: `src/tsum/features/curvature.py`, `src/tsum/models/m4_rule.py`
- Test: `tests/test_curvature.py`

**Interfaces:**
- Consumes: `tsum.schema` (`HZ`, `OBS_STEPS`, `PRED_STEPS`, `KAPPA_ABS_MAX`, `PRED_COLS`, `bev_obs_mask`, `roi_mask`), `sehyun_1130/{rules.py, baseline.py}`
- Produces:
  - `estimate_ego_kinematics(ego_pose: np.ndarray, tc: int, window_steps: int = 10) -> tuple[float, float, float]` (`v_ego, omega_ego, kappa`)
  - `to_curved_lateral(x: np.ndarray, y: np.ndarray, kappa: float | np.ndarray) -> np.ndarray`
  - `score_m4_windows(past_xy: np.ndarray, fut_xy: np.ndarray, ego_pose_rows: np.ndarray, tc_arr: np.ndarray, sehyun_dir: Path, roi_valid: np.ndarray | None = None, *, apply_curvature: bool = True) -> np.ndarray`
  - `run_m4_and_roi_ablations(cfg: dict, split: str, out_dir: Path) -> dict[str, Path]` (returns per-seed paths `m3_s{0,1,2}`, `m3_roi_s{0,1,2}`, `m4_s{0,1,2}`, `m4_roi_s{0,1,2}`, plus `m1`, `m2_cv`, `oracle`, `oracle_curv`)

- [ ] **Step 1: Write failing tests in `tests/test_curvature.py`**

```python
def test_curvature_causal_and_smooth_across_roi():
    # Review Focus #1: strict causality + smooth C^inf arc across x in [0, 35] at max clip |kappa|=0.05
    t = np.arange(110) * 0.1
    R = 100.0
    theta = (15.0 / R) * t
    pose_a = np.stack([R * np.sin(theta), R * (1 - np.cos(theta)), theta], axis=1)
    pose_b = pose_a.copy()
    pose_b[41:, :] += 999.0
    assert estimate_ego_kinematics(pose_a, tc=40) == estimate_ego_kinematics(pose_b, tc=40)
    xs = np.linspace(0.0, 35.0, 71)
    # Vehicle staying on R=20m arc center (d=0) up to x=19m, and straight x=0..35m at y=0
    y_arc = to_curved_lateral(xs, np.zeros_like(xs), 0.05)
    assert np.isfinite(y_arc).all()
    assert np.max(np.abs(np.diff(y_arc))) < 0.55  # smooth O(x) growth, no +2.24 m jump at x=17 m


def test_curvature_heading_wrap_clip_and_continuity():
    theta = np.linspace(np.pi - 0.1, np.pi + 0.1, 30)
    wrapped = (theta + np.pi) % (2 * np.pi) - np.pi
    pose = np.stack([np.arange(30) * 1.5, np.zeros(30), wrapped], axis=1)
    _, _, kappa = estimate_ego_kinematics(pose, tc=25)
    assert np.isfinite(kappa) and abs(kappa) <= KAPPA_ABS_MAX
    slow_pose = np.column_stack([np.arange(30) * 0.05, np.zeros(30), np.linspace(0, 0.5, 30)])
    assert estimate_ego_kinematics(slow_pose, tc=20)[2] == 0.0
    y_small = to_curved_lateral(np.array([35.0]), np.array([3.5]), 9.9e-5)
    y_large = to_curved_lateral(np.array([35.0]), np.array([3.5]), 1.01e-4)
    assert abs(float(y_small[0] - y_large[0])) < 0.01


def test_circular_lane_compensation_and_m4_suppresses_curve_fp(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    R, d_true = 100.0, -3.5
    x_rel = np.full(50, 25.0)
    y_rel = R - np.sqrt((R - d_true) ** 2 - x_rel ** 2)
    assert np.allclose(to_curved_lateral(x_rel, y_rel, 1.0 / R), d_true, atol=1e-4)
    theta = np.arange(110) * 0.015
    ego_pose = np.tile(np.stack([R * np.sin(theta), R * (1 - np.cos(theta)), theta], 1), (1, 1, 1))
    alarms = score_m4_windows(
        np.stack([x_rel[:20], y_rel[:20]], 1)[None],
        np.stack([x_rel[20:], y_rel[20:]], 1)[None],
        ego_pose, np.array([40]), ws["sehyun_dir"],
    )
    assert alarms.tolist() == [0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_curvature.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tsum.features.curvature'`.

- [ ] **Step 3: Implement `curvature.py` and `m4_rule.py`**

1. `curvature.py`: `estimate_ego_kinematics` slices `ego_pose[max(0, tc - window_steps) : tc + 1]`, filters finite rows (`< 2` valid rows → `(0.0, 0.0, 0.0)`), computes `v_ego` and `np.unwrap`-based linear-regression `omega_ego`, sets `kappa = 0.0` if `v_ego < 1.5`, else clips `omega_ego / v_ego` to `[-KAPPA_ABS_MAX, KAPPA_ABS_MAX]` (`[-0.05, 0.05]`). `to_curved_lateral` uses `y - 0.5 * kappa * x**2` for `|kappa| < 1e-4` and exact circular arc `np.where(kappa > 0, R - r_dist, r_dist + R)` everywhere for `|kappa| >= 1e-4`.
2. `m4_rule.py`: masks `PAST` outside BEV (`bev_obs_mask`) to `np.nan` before `rules.alarm_from_prediction` (matching `alarm_score.py:70`). `run_m4_and_roi_ablations` reads `pred_e2-p25-s{0,1,2}.npy` + `pred_cv.npy` + `index.npy` (when present) and generates per-seed `alarm_m3_s{0,1,2}.csv`, `alarm_m3_roi_s{0,1,2}.csv`, `alarm_m4_s{0,1,2}.csv`, `alarm_m4_roi_s{0,1,2}.csv`, plus `alarm_m1.csv`, `alarm_m2_cv.csv`, `alarm_oracle.csv`, `alarm_oracle_curv.csv` (`Oracle`/`Oracle+y_curv` set `FUT` to `np.nan` only where `steps >= T` or `~valid`, reusing existing PBL CSVs when verified present). Use PBL's vectorized `candidates()` prefilter so 5.24M rows finish in seconds.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_curvature.py -v`
Expected: PASS.

- [ ] **Step 5: Verify ownership & commit**

Run: `python scripts/check_ownership.py --member 김태형 --owner-integration && git add src/tsum/features/curvature.py src/tsum/models/m4_rule.py tests/test_curvature.py && git commit -m "feat(track2): 매끄러운 인과적 곡률 보정 및 시드별 M1-M4·Oracle 절제 모듈 구현"`
Expected: Exit code 0.

---

### Task 4: Past Features (`26 cols`), Frozen E2 Features/192d Embedding (`16 cols` + `train-3` M3), & Memory-Safe `M6-A` MLP [Phase 1-H2b — Hydrogen]

**Files:**
- Create: `src/tsum/features/past_features.py`, `src/tsum/features/e2_features.py`, `src/tsum/models/m6_mlp.py`
- Test: `tests/test_past_features.py`, `tests/test_e2_features.py`

**Interfaces:**
- Consumes: `tsum.schema` (`KEY_COLS`, `PAST_FEATURE_COLS`, `E2_FEATURE_COLS`, `OBS_STEPS`, `PRED_STEPS`, `LABEL_FRAMES`, `roi_mask`, `bev_obs_mask`), `tsum.features.curvature`, `tsum.models.m4_rule`, `~/26-2_PBL/bevtraj/{model.py, dataset.py, baselines.py}` (read-only runtime import)
- Produces:
  - `extract_past_window_features(obs_xy: np.ndarray, obs_valid: np.ndarray, ego_pose: np.ndarray, tc: int) -> dict[str, float]`
  - `build_past_feature_table(shard_path: Path, index_rows: np.ndarray, out_parquet: Path, *, roi_cfg: dict | None = None) -> Path` (`index_rows` is strictly `(row, tc, slot)`)
  - `summarize_e2_predictions(past_xy: np.ndarray, pred_seeds_xy: np.ndarray, cv_xy: np.ndarray, ego_pose: np.ndarray, tc: int, sehyun_dir: Path) -> dict[str, float]`
  - `extract_e2_features_and_embeddings(cfg: dict, shard_name: str, roi_index: np.ndarray, out_dir: Path, device: str = "cuda", *, dev_m3_out_dir: Path | None = None) -> tuple[Path, Path]`
  - `CutInMLP(in_dim: int, hidden: tuple[int, int] = (128, 64), dropout: float = 0.2)`
  - `make_scenario_folds(seq_ids: np.ndarray, y: np.ndarray, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]`
  - `train_m6a_oof_and_predict(fit_df: pd.DataFrame, fit_emb: np.ndarray, labels_fit_csv: Path, dev_df: pd.DataFrame, dev_emb: np.ndarray, val_df: pd.DataFrame, val_emb: np.ndarray, out_dir: Path, *, hardneg_fit_csv: Path | None = None, neg_ratio: int = 20, seeds: tuple[int, ...] = (0, 1, 2), n_folds: int = 3, epochs: int = 20, batch_size: int = 1024, device: str = "cuda") -> dict[str, Path]` (`{"oof_fit", "pred_dev", "pred_val", "metrics_json"}`)

- [ ] **Step 1: Write failing tests in `tests/test_past_features.py` and `tests/test_e2_features.py`**

```python
# tests/test_past_features.py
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


def test_build_past_feature_table_uses_tc_convention_and_roi(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    index_rows = np.array([[0, 29, 0], [1, 29, 0]], dtype=np.int64)  # row 0 in ROI, row 1 x=45m outside ROI
    out = build_past_feature_table(ws["cache_val"], index_rows, tmp_path / "past.parquet")
    df = pd.read_parquet(out)
    assert tuple(df.columns) == (*KEY_COLS, *PAST_FEATURE_COLS)
    assert len(df) == 1 and int(df["timestep"].iloc[0]) == 29 and (df["x_tc"] <= 35.0).all()
```

```python
# tests/test_e2_features.py
def test_summarize_e2_predictions_unsigned_y_and_no_crossing_fallback(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    past_xy = np.column_stack([np.full(20, 15.0), np.linspace(-3.4, -2.2, 20)])
    pred_s0 = np.column_stack([np.full(30, 15.0), np.linspace(-2.1, -0.2, 30)])
    pred_seeds = np.stack([pred_s0, pred_s0 + 0.1, pred_s0 - 0.1], axis=0)
    cv_xy = np.column_stack([np.full(30, 15.0), np.full(30, -2.2)])
    ego_pose = np.column_stack([np.arange(110) * 1.5, np.zeros(110), np.zeros(110)])
    summary = summarize_e2_predictions(past_xy, pred_seeds, cv_xy, ego_pose, tc=30, sehyun_dir=ws["sehyun_dir"])
    assert tuple(summary) == E2_FEATURE_COLS
    assert summary["y_curv_pred_25s"] >= 0.0  # unsigned |y_curv_pred|
    assert summary["e2_rule_alarm_vote"] == 1.0 and summary["seed_std_3s"] > 0.0
    far_pred = np.column_stack([np.full(30, 15.0), np.full(30, -3.5)])
    no_cross = summarize_e2_predictions(past_xy, np.stack([far_pred] * 3), far_pred, ego_pose, tc=30, sehyun_dir=ws["sehyun_dir"])
    assert no_cross["t_cross_pred"] == 31.0 and no_cross["x_at_cross_pred"] == 15.0 and no_cross["stay_ratio_after_cross"] == 0.0


def test_m6a_oof_disjoint_scenarios_excludes_ambiguous_and_logs_best_epoch(tmp_path):
    rng = np.random.default_rng(0)
    cols = list(KEY_COLS) + list(PAST_FEATURE_COLS) + list(E2_FEATURE_COLS)
    def make_df(n_seqs, offset):
        rows = []
        for s in range(n_seqs):
            for t in range(20, 26):
                rows.append({"seq_id": f"seq_{offset+s}", "track_id": f"t_{s}", "timestep": t,
                             **{c: float(rng.normal()) for c in (*PAST_FEATURE_COLS, *E2_FEATURE_COLS)}})
        return pd.DataFrame(rows, columns=cols)
    fit_df, dev_df, val_df = make_df(6, 0), make_df(3, 100), make_df(3, 200)
    labels = pd.DataFrame([
        ("seq_0", "t_0", "cut_in", 0, 23, 23, "left", "v0.3.1"),
        ("seq_1", "t_1", "cut_in", 0, 23, 23, "left", "v0.3.1"),
        ("seq_2", "t_2", "cut_in", 0, 23, 23, "left", "v0.3.1"),
        ("seq_3", "t_3", "cut_in_ambiguous", 0, 23, 23, "left", "v0.3.1"),
    ], columns=LABEL_COLS)
    lbl_csv = tmp_path / "labels.csv"
    labels.to_csv(lbl_csv, index=False)
    out = train_m6a_oof_and_predict(
        fit_df, rng.normal(size=(len(fit_df), 192)).astype(np.float16), lbl_csv,
        dev_df, rng.normal(size=(len(dev_df), 192)).astype(np.float16),
        val_df, rng.normal(size=(len(val_df), 192)).astype(np.float16),
        tmp_path / "m6a_out", seeds=(0,), n_folds=3, epochs=3, device="cpu",
    )
    oof = pd.read_parquet(out["oof_fit"])
    assert len(oof) == len(fit_df) and oof["m6a_prob"].between(0.0, 1.0).all()
    meta = json.loads(out["metrics_json"].read_text(encoding="utf-8"))
    assert "best_epochs" in meta
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_past_features.py tests/test_e2_features.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `past_features.py`, `e2_features.py`, and `m6_mlp.py`**

1. `past_features.py`: compute all 26 `PAST_FEATURE_COLS` using `estimate_ego_kinematics` + `to_curved_lateral`, guard division/empty fits and end-frame (`101..109`) outliers to finite floats, enforce `tc >= OBS_STEPS - 1`, filter with `roi_mask(..., **roi_cfg)`.
2. `e2_features.py`: `summarize_e2_predictions` computes unsigned `|y_curv_pred|` at 1/2/2.5/3 s, 25-step `min_abs_y_curv_pred`/`min_dist_to_bound_pred`, finite fallback (`t_cross_pred=31.0, x_at_cross_pred=x_tc, stay_ratio_after_cross=0.0`), CV diff, 3-seed alarm vote, and seed stds. `extract_e2_features_and_embeddings` imports `TrajModel` from `cfg["pbl"]["repo_dir"]`, constructs `TrajModel(ckpt["hyper_parameters"]["cfg"])` (preserving non-persistent `input_scale`), strips `model.` prefix, sets `eval()` + `torch.inference_mode()`, builds neighbor tensors identically to `dataset.py:35-53` (including `object_category == 0` neighbors and `time_pad[agent_pad, -1] = False`), captures `s0` `model.social` output `[:, 0]` as `float16`, saves `features_e2_<shard>.parquet` + `emb_e2_<shard>.npy`, and if `dev_m3_out_dir` is given writes `alarm_m3_dev_s{0,1,2}.csv`.
3. `m6_mlp.py`: `StratifiedGroupKFold(n_splits=n_folds)` on `seq_id`; per fold exclude `cut_in_ambiguous`, retain 100% positives + 100% `hardneg_fit_csv` `[t_cross-25, t_cross]` + stratified `neg_ratio` general negatives; fit `StandardScaler` on fold train only; train CPU-streamed mini-batches on `device` with `BCEWithLogitsLoss(pos_weight=...)`, tracking `best_epoch` per seed (logging warning if `best_epoch == 0`); write `m6a_oof_fit.parquet`, `m6a_pred_dev.parquet`, `m6a_pred_val.parquet`, and `m6a_metrics.json`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_past_features.py tests/test_e2_features.py -v`
Expected: PASS.

- [ ] **Step 5: Verify ownership & commit**

Run: `python scripts/check_ownership.py --member 김태형 --owner-integration && git add src/tsum/features/past_features.py src/tsum/features/e2_features.py src/tsum/models/m6_mlp.py tests/test_past_features.py tests/test_e2_features.py && git commit -m "feat(track2): 과거 26특징, Frozen E2 192d 추출기 및 메모리 안전 M6-A OOF MLP 구현"`
Expected: Exit code 0.

---

### Task 5: `M5`/`M6-B` LightGBM, Vectorized `PR-AUC_env`, Strictly Monotonic Platt (`a > 0`), Bootstrap CI, & 5-Subset Tables/Figures [Phase 1-H3 — Hydrogen]

**Files:**
- Create: `src/tsum/models/m5_lgbm.py`, `src/tsum/models/m6_stack.py`, `src/tsum/eval/metrics_adapter.py`, `src/tsum/eval/pr_curve.py`, `src/tsum/eval/operating_point.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `tsum.schema` (`KEY_COLS`, `PAST_FEATURE_COLS`, `E2_FEATURE_COLS`, `CURVE_STEPS`, `CURVE_DEG`, `AV2_ATTRIBUTION`, `validate_dev_selection_lock`), `sehyun_1130/metrics.py`
- Produces:
  - `sample_train_fit_rows(fit_df: pd.DataFrame, labels_csv: Path, hardneg_csv: Path, neg_ratio: int = 20, seed: int = 0) -> pd.DataFrame`
  - `train_and_predict_m5(fit_df, labels_fit_csv, hardneg_fit_csv, dev_df, val_df, out_dir, *, neg_ratio: int = 20, seed: int = 0) -> dict[str, Path]`
  - `train_and_predict_m6b(fit_df, labels_fit_csv, hardneg_fit_csv, dev_df, val_df, out_dir, *, include_m6a_oof: bool = True, neg_ratio: int = 20, seed: int = 0) -> dict[str, Path]`
  - `score_alarm_table(labels_csv: Path, alarm_df: pd.DataFrame, exclude_csvs: list[Path], hardneg_csv: Path | None, sehyun_dir: Path) -> dict`
  - `build_threshold_grid(probs: np.ndarray, n_active: int = 80, n_anchors: int = 20) -> np.ndarray`
  - `monotone_pr_auc(recalls: np.ndarray, precisions: np.ndarray) -> float`
  - `compute_episode_pr_curve(labels_csv: Path, prob_df: pd.DataFrame, exclude_csvs: list[Path], hardneg_csv: Path | None, sehyun_dir: Path) -> tuple[pd.DataFrame, float, dict[int, float]]`
  - `fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]` (`{"a": float (> 0), "b": float}`)
  - `apply_platt(probs: np.ndarray | float, cal: dict[str, float]) -> np.ndarray | float`
  - `scenario_bootstrap_ci(labels_csv: Path, alarm_df: pd.DataFrame, exclude_csvs: list[Path], hardneg_csv: Path | None, sehyun_dir: Path, *, n_boot: int = 1000, seed: int = 42) -> dict[str, tuple[float, float]]`
  - `select_m6_and_lock_thresholds(dev_probs: dict[str, pd.DataFrame], dev_m3_recall: float, labels_csv: Path, exclude_csvs: list[Path], hardneg_csv: Path | None, sehyun_dir: Path, out_json: Path) -> dict`
  - `evaluate_model_subsets(model_name: str, alarm_df: pd.DataFrame, prob_df: pd.DataFrame | None, shard_path: Path, labels_csv: Path, exclude_dir: Path, hardneg_csv: Path | None, sehyun_dir: Path, *, with_ci: bool = False) -> list[dict]` (`exclude_dir` supplies `t_cross_44미만.csv`, `20m초과.csv`, `track_fragment_라벨분.csv` when present)
  - `generate_final_tables_and_figures(eval_summary_csv: Path, curves_dict: dict[str, pd.DataFrame], tables_dir: Path, figures_dir: Path) -> list[Path]`

- [ ] **Step 1: Write failing tests in `tests/test_eval.py`**

```python
def test_m5_m6b_feature_isolation_disjoint_splits_and_post_crossing_y0(tmp_path):
    rng = np.random.default_rng(7)
    def make_split(prefix, n_seqs):
        rows = [
            {"seq_id": f"{prefix}_{s}", "track_id": "veh_1", "timestep": t,
             **{c: float(rng.normal()) for c in (*PAST_FEATURE_COLS, *E2_FEATURE_COLS)},
             "m6a_prob": float(rng.uniform())}
            for s in range(n_seqs) for t in range(19, 80)
        ]
        return pd.DataFrame(rows)
    fit_df, dev_df, val_df = make_split("fit", 4), make_split("dev", 2), make_split("val", 2)
    lbl_csv, hn_csv = tmp_path / "fit_labels.csv", tmp_path / "fit_hn.csv"
    pd.DataFrame([("fit_0", "veh_1", "cut_in", 30, 55, 55, "left", "v0.3.1")], columns=LABEL_COLS).to_csv(lbl_csv, index=False)
    pd.DataFrame([("fit_1", "veh_1", 50, "lane_encroachment", 12.0)], columns=HARDNEG_COLS).to_csv(hn_csv, index=False)
    sampled = sample_train_fit_rows(fit_df, lbl_csv, hn_csv, neg_ratio=2, seed=0)
    assert (sampled.loc[(sampled["seq_id"] == "fit_0") & (sampled["timestep"] > 55), "y"] == 0).all()
    assert len(sampled.loc[(sampled["seq_id"] == "fit_1") & sampled["timestep"].between(25, 50)]) == 26
    m5_out = train_and_predict_m5(fit_df, lbl_csv, hn_csv, dev_df, val_df, tmp_path / "m5", neg_ratio=2)
    assert pd.read_parquet(m5_out["pred_dev"])["prob"].between(0.0, 1.0).all()
    with pytest.raises(ValueError, match="m6a_prob"):
        train_and_predict_m6b(fit_df, lbl_csv, hn_csv, dev_df.drop(columns=["m6a_prob"]), val_df, tmp_path / "m6b_err")
    with pytest.raises(ValueError, match="disjoint|leak"):
        train_and_predict_m6b(fit_df, lbl_csv, hn_csv, fit_df.iloc[:10], val_df, tmp_path / "m6b_leak")
    m6_out = train_and_predict_m6b(fit_df, lbl_csv, hn_csv, dev_df, val_df, tmp_path / "m6b", neg_ratio=2)
    assert pd.read_parquet(m6_out["pred_val"])["prob"].between(0.0, 1.0).all()


def test_fast_pr_sweep_matches_sehyun_metrics_exactly(tmp_path):
    # Review Focus #3: vectorized sweep in pr_curve.py MUST match sehyun_1130/metrics.py::evaluate()
    # across all thresholds (including n_ep==0, hard_neg_fp, excluded tracks, non-monotonic prec).
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    prob_df = pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "prob": 0.85},
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 41, "prob": 0.90},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "prob": 0.60},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 45, "prob": 0.95},
    ])
    curve, auc_val, r_at_fp = compute_episode_pr_curve(
        ws["val_labels_csv"], prob_df, [], ws["val_hardneg_csv"], ws["sehyun_dir"]
    )
    assert np.isfinite(auc_val) and set(r_at_fp) == {1000, 1500, 2960}
    for _, row in curve.head(10).iterrows():
        alarm_df = prob_df.assign(alarm=(prob_df["prob"] >= row["threshold"]).astype(int))[["seq_id", "track_id", "timestep", "alarm"]]
        ref = score_alarm_table(ws["val_labels_csv"], alarm_df, [], ws["val_hardneg_csv"], ws["sehyun_dir"])
        assert int(row["false_alarms"]) == int(ref["event"]["n_false_alarm_episodes"])
        assert float(row["event_recall"]) == pytest.approx(float(ref["event"]["recall"] or 0.0))


def test_platt_calibrator_is_strictly_monotonic_and_alarm_preserving():
    # Review Focus #2: a > 0 strictly monotonic Platt preserves every threshold decision identically
    rng = np.random.default_rng(42)
    raw = rng.uniform(1e-4, 0.999, size=5000)
    y = (rng.uniform(size=5000) < (raw ** 3)).astype(int)
    cal = fit_platt_calibrator(raw, y)
    assert cal["a"] > 0.0 and np.isfinite(cal["b"])
    for tau in (0.05, 0.25, 0.5, 0.85):
        assert np.array_equal(apply_platt(raw, cal) >= apply_platt(tau, cal), raw >= tau)


def test_select_m6_lock_schema_and_subset_export(tmp_path):
    ws = make_mock_workspace(tmp_path, n_seqs=3)
    prob_df = pd.DataFrame([
        {"seq_id": ws["cutin_seq_id"], "track_id": "cutin_veh", "timestep": 40, "prob": 0.92},
        {"seq_id": ws["hardneg_seq_id"], "track_id": "hn_veh", "timestep": 40, "prob": 0.15},
    ])
    lock = select_m6_and_lock_thresholds(
        {"m5": prob_df, "m6a": prob_df, "m6b": prob_df}, dev_m3_recall=0.75,
        labels_csv=ws["val_labels_csv"], exclude_csvs=[], hardneg_csv=ws["val_hardneg_csv"],
        sehyun_dir=ws["sehyun_dir"], out_json=tmp_path / "lock.json",
    )
    assert validate_dev_selection_lock(lock)["target_high_recall"] == pytest.approx(0.80)
    assert "op_high_recall" in lock["thresholds"]["m6b"] and "op_balanced" in lock["thresholds"]["m6b"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement Task 5 modules**

1. `m5_lgbm.py` & `m6_stack.py`: `sample_train_fit_rows` excludes `cut_in_ambiguous`, labels `[t_cross-25, t_cross]` as `y=1` and all other frames (`t > t_cross` included) as `y=0`, keeps 100% of `hard_negatives` `[t_cross_idx-25, t_cross_idx]`, stratifies general negatives by `neg_ratio`. `m5_lgbm.py` restricts features strictly to `PAST_FEATURE_COLS`; `m6_stack.py` validates fit/dev `seq_id` disjointness and `m6a_prob` presence when `include_m6a_oof=True`.
2. `metrics_adapter.py`: converts DataFrames to `list[dict]` before calling `sehyun_1130/metrics.py::evaluate()` (avoiding generator crash in real `metrics.py`), normalizes IDs, handles `None` metrics safely.
3. `pr_curve.py`: fast vectorized episode sweeper indexing only active `prob >= min_tau` rows per track, replicating `metrics.py` episode merge, `[t_start, t_cross]` hit, `lead_time_s`, `hard_negatives`, and `exclude_csvs` rules identically. `monotone_pr_auc` drops `n_ep == 0`, prepends `(0.0, p_env[0])` if `r_sorted[0] > 0`, integrates with `np.trapezoid`.
4. `operating_point.py`: `fit_platt_calibrator` uses `scipy.optimize.minimize` (L-BFGS-B with bound `a >= 1e-3`) minimizing NLL on logit-clipped `raw_probs` against un-sampled `train-dev` labels; `select_m6_and_lock_thresholds` locks `Op-HighRecall` (`target_recall = max(0.80, dev_m3_recall)`), `Op-Balanced` (max Event F1), and Platt params into `validate_dev_selection_lock`-compliant JSON. `evaluate_model_subsets` scores `main`, `straight`, `curve` (`CURVE_STEPS=49`), `le20m` (precision/FP nulled), `tcross_25_43` (precision/FP nulled), plus optional scenario bootstrap 95% CI. `generate_final_tables_and_figures` writes `model_comparison.{csv,md}`, `model_ablation.{csv,md}`, `model_straight_curve.{csv,md}`, `pr_curves.png`, and `fp_comparison.png` with `AV2_ATTRIBUTION`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_eval.py -v`
Expected: PASS.

- [ ] **Step 5: Verify ownership & commit**

Run: `python scripts/check_ownership.py --member 김태형 --owner-integration && git add src/tsum/models/m5_lgbm.py src/tsum/models/m6_stack.py src/tsum/eval/metrics_adapter.py src/tsum/eval/pr_curve.py src/tsum/eval/operating_point.py tests/test_eval.py && git commit -m "feat(track4): M5/M6-B, 고속 PR-AUC_env, 단조 Platt 보정 및 5개 부분집합 평가 구현"`
Expected: Exit code 0.

---

### Task 6: Webapp 2-Stage Alert UX (`Op-HighRecall` + `Op-Balanced`), `app.js:79` Bugfix, Memory-Safe `webapp_export.py`, `case_plots.py` Fixes, & Doc Sync [Phase 1-H4 — Hydrogen]

**Files:**
- Modify: `src/tsum/webapp_export.py`, `src/tsum/eval/case_plots.py`, `webapp/app.js`, `webapp/index.html`, `webapp/style.css`, `tests/test_webapp_export.py`, `docs/superpowers/specs/2026-12-09-cutin-false-alarm-reduction-design.md`

**Interfaces:**
- Consumes: `tsum.schema` (`CURVE_STEPS`, `CURVE_DEG`, `KAPPA_ABS_MAX`, `AV2_ATTRIBUTION`, `WEBAPP_BUNDLE_REQUIRED_KEYS`, `ERROR_CASE_COLS`), `tsum.eval.operating_point.apply_platt` (optional display calibration)
- Produces:
  - `export_webapp_bundle(..., model_info: dict[str, dict] | None = None, platt_calibrators: dict[str, dict] | None = None) -> Path` supporting `models_info[name].thresholds = {"high_recall": float, "balanced": float}` (and backward-compatible `threshold`), sampling 40 scenarios BEFORE filtering `model_preds`.
  - `plot_error_cases(..., thresholds: dict[str, dict[str, float]] | None = None) -> list[Path]` drawing `Op-HighRecall` and `Op-Balanced` dashed lines on `M5`/`M6` and placing `M1`/`M3` alarm labels inside top-left without y-axis overlap.

- [ ] **Step 1: Write failing tests in `tests/test_webapp_export.py`**

```python
def test_webapp_dual_thresholds_and_late_tcross_support(tmp_path):
    # Review Focus #5: late t_cross=95 included, dual thresholds preserved alongside alarm+prob,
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
    js = (Path(__file__).resolve().parents[1] / "webapp/app.js").read_text(encoding="utf-8")
    assert "!pred.alarm" not in js
    assert "high_recall" in js and "balanced" in js
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_webapp_export.py -v`
Expected: FAIL (`t_cross=95` dropped by `MIN_REVEAL_STEPS=20`, `!pred.alarm` still in `webapp/app.js`).

- [ ] **Step 3: Implement Task 6 updates**

1. `webapp_export.py`: import `CURVE_STEPS` (`49`), `CURVE_DEG` (`5.0`), `KAPPA_ABS_MAX` (`0.05`) from `tsum.schema`; change `_ref_ok` / reveal window to require at least `MIN_REVEAL_STEPS = 10` (`1.0 s`, using `min(20, n_steps - 1 - t_ref)` so `t_cross ∈ [90, 99]` is kept); select the 40 scenario `seq_id`s **first** before building `PredIndex` (avoiding 21M-row `.map(normalize_id)` scans); support `thresholds: {"high_recall", "balanced"}` and optional `platt_calibrators` display transform on `prob` + `thresholds`.
2. `webapp/app.js`, `webapp/index.html`, `webapp/style.css`: fix `modelThreshold` (`app.js:78-81`) by removing `!pred.alarm` and returning `{high_recall, balanced}` whenever finite; draw both `예고 (Op-HighRecall)` and `확정 (Op-Balanced)` dashed lines in `drawTimeline` and `renderTimelineLegend`; keep `Op-HighRecall` as the primary `judgeModel` / Session Summary verdict while displaying a 2-stage confirmation badge (`예고 O · 확정 O/X`) in the round result panel (aligned with `pbl/outputs/carla_cutin/carla_bev_only.mp4`).
3. `case_plots.py`: filter `model_preds` to case `seq_id`s before calling `normalize_id`; place `M1/M3 alarm` labels inside top-left (`x=0.15, ha="left"`) instead of `x=-0.1`; accept optional `thresholds` dict to plot `Op-HighRecall`/`Op-Balanced` horizontal lines on `M5`/`M6`.
4. `docs/superpowers/specs/2026-12-09-cutin-false-alarm-reduction-design.md`: add top banner pointing to v2 spec (`2026-12-13`), correct E2 param count (`188만` → `183만 (1,833,084)`), `어려운 음성 4,484대`, `급감속 > 3.4 m/s²`, and remove stale `feat/track*` PR phrasing.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_webapp_export.py -v`
Expected: PASS.

- [ ] **Step 5: Verify ownership & commit**

Run: `python scripts/check_ownership.py --member 김태형 --owner-integration && git add src/tsum/webapp_export.py src/tsum/eval/case_plots.py webapp/ tests/test_webapp_export.py docs/superpowers/specs/2026-12-09-cutin-false-alarm-reduction-design.md && git commit -m "feat(track5): 웹앱 2단 임계값 UX·버그 수정, 40시나리오 선필터링 및 사례 그림 보강"`
Expected: Exit code 0.

---

### Task 7: `scripts/run_pipeline.py` Full Integration Refactor & Mock End-to-End Test [Phase 2 — Neon]

**Files:**
- Modify: `scripts/run_pipeline.py`, `tests/test_schema.py`

**Interfaces:**
- Consumes: All Task 2–6 entry points (`extract_split_labels`, `verify_val_parity`, `check_roi_coverage`, `build_train_fit_dev_splits`, `run_m4_and_roi_ablations`, `build_past_feature_table`, `extract_e2_features_and_embeddings`, `train_m6a_oof_and_predict`, `train_and_predict_m5`, `train_and_predict_m6b`, `select_m6_and_lock_thresholds`, `evaluate_model_subsets`, `compute_episode_pr_curve`, `generate_final_tables_and_figures`, `classify_error_and_success_cases`, `plot_error_cases`, `export_webapp_bundle`)
- Produces:
  - End-to-end RAM-safe `scripts/run_pipeline.py` supporting `--stage {labels,m4_past,e2_m6a,train_lgbm_dev,val_freeze,post_analysis,all}` with complete 11-model × 5-subset `val_freeze` and repo deliverable sync to `results/{tables,figures}/`.

- [ ] **Step 1: Write failing tests in `tests/test_schema.py`**

```python
def test_val_eval_keys_t0_conversion_and_no_m3_roi_fallback(tmp_path):
    # Review Focus #4: t0 -> t0 + 19 unconditionally even when t0.min() > 0; post_analysis rejects M3+ROI fallback
    import scripts.run_pipeline as rp
    ws = make_mock_workspace(tmp_path, n_seqs=2)
    alarm_dir = tmp_path / "alarm_val"
    alarm_dir.mkdir()
    np.save(alarm_dir / "index.npy", np.array([[0, 5, 0], [0, 10, 0]], dtype=np.int32))
    paths = {"cache_root": ws["cache_root"], "val_alarm_dir": alarm_dir}
    keys = rp._build_val_eval_keys(paths)
    assert keys["timestep"].tolist() == [24, 29]  # t0 + 19 even though min(t0)=5 > 0
    m4_dir = tmp_path / "tsum" / "eval" / "val" / "m4"
    m4_dir.mkdir(parents=True)
    (m4_dir / "alarm_m3_roi_s0.csv").write_text("seq_id,track_id,timestep,alarm\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        rp._resolve_canonical_m3_csv(m4_dir, tmp_path / "empty_pbl_score")


def test_pipeline_mock_e2e_all_stages_and_lock_enforcement(tmp_path, monkeypatch):
    import scripts.run_pipeline as rp
    from tsum.schema import validate_dev_selection_lock
    ws = make_mock_workspace(tmp_path / "pbl_mock", n_seqs=4)
    tsum_root = tmp_path / "tsum_out"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"pbl:\n  repo_dir: {tmp_path}\n  data_root: {tmp_path / 'pbl_mock'}\n"
        f"  sehyun_dir: {ws['sehyun_dir']}\n  cache_dir: {ws['cache_root']}\n"
        f"  av2_dir: {ws['av2_val'].parent}\n  e2_ckpts: []\n"
        f"tsum_data_root: {tsum_root}\nroi: {{x_min: 0.0, x_max: 35.0, y_abs: 8.0}}\n"
        f"split: {{fit_prefixes: ['0', '1', '2'], dev_prefixes: ['3'], val_split: val}}\n"
        f"eval: {{seeds: [0], n_folds: 2, neg_ratio: 2}}\n",
        encoding="utf-8",
    )
    # Monkeypatch heavy GPU E2 extractor to emit deterministic finite mock E2 features + float16 emb + dev M3 CSV
    assert rp.main(["--stage", "all", "--config", str(cfg_path), "--tsum-root", str(tsum_root), "--device", "cpu"]) == 0
    lock = json.loads((tsum_root / "eval/dev_selection_lock.json").read_text(encoding="utf-8"))
    assert validate_dev_selection_lock(lock)["selected_m6"] in {"m6a", "m6b"}
    summary = pd.read_csv(tsum_root / "eval/val/val_eval_summary.csv")
    assert {"main", "straight", "curve"}.issubset(set(summary["subset"]))
    bundle = json.loads((tsum_root / "webapp_bundle/webapp_bundle.json").read_text(encoding="utf-8"))
    assert "thresholds" in bundle["meta"]["models_info"]["M6"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_schema.py -k "val_eval_keys or mock_e2e" -v`
Expected: FAIL.

- [ ] **Step 3: Refactor `scripts/run_pipeline.py`**

1. `_resolve_paths`: populate expanded absolute strings into `resolved_cfg["pbl"]` (`repo_dir`, `data_root`, `sehyun_dir`, `cache_dir`, `av2_dir`, `alarm_val_dir`, `e2_ckpts`).
2. `_build_roi_index`: apply `bev_obs_mask` for `obs_count >= 10` and pass `cfg["roi"]` to `roi_mask`; emit `(row, tc, slot)`.
3. `_build_val_eval_keys`: unconditionally convert `t0 -> t0 + (OBS_STEPS - 1)` with vectorized NumPy/Pandas indexing (no `min(initial=0)` bug, no 5.24M Python tuple loop); fail closed if `index.npy` missing unless explicit `allow_fallback=True` in mock tests.
4. `_run_labels`: pass `enforce=False` to `check_roi_coverage` on `mf_val` (audit-only, zero `mf_val` ROI tuning) and `enforce=True` inside `build_train_fit_dev_splits` on `train-0..3`.
5. `_run_e2_m6a`: stream shards to disk, `del merged_parts` immediately before `train_m6a`, pass `hardneg_fit_csv` & `neg_ratio=cfg["eval"]["neg_ratio"]`, record `train_m6a` return paths in `runs/m6a/m6a_paths.json`, pass `dev_m3_out_dir=tsum_root / "eval" / "dev"` when extracting `train-3` so `alarm_m3_dev_s{0,1,2}.csv` is produced automatically.
6. `_run_train_lgbm_dev`: read `m6a_paths.json`, pass `neg_ratio`, drop `val` DataFrames until needed, compute `dev_m3_recall` as 3-seed mean of `eval/dev/alarm_m3_dev_s{0,1,2}.csv` when `--dev-m3-recall` is unset.
7. `_run_val_freeze`: validate `dev_selection_lock.json` via `validate_dev_selection_lock`, score all 11 models (`M1`, `M2`, `M3` 3-seed mean±std, `M3+ROI`, `M4`, `M4+ROI`, `M5 @ HR/Bal`, `M6 @ HR/Bal`, `M6-B no OOF`, `Oracle`, `Oracle+y_curv`) across all 5 subsets (`main`, `straight`, `curve`, `le20m`, `tcross_25_43`) with scenario bootstrap 95% CI, write `results/tables/model_*.{csv,md}` and `results/figures/{pr_curves*,fp_comparison*}` as well as `tsum_root/eval/val/`.
8. `_run_post_analysis`: use `_resolve_canonical_m3_csv` (`alarm_m3_s0.csv` / `alarm_e2-p25-s0.csv` ONLY, never `alarm_m3_roi*`) and `alarm_m1.csv` / `alarm_rule_baseline.csv`; copy `error_taxonomy.csv`/`error_cases.csv` to `results/tables/` and case PNGs to `results/figures/cases/`; pass raw `thresholds` to `plot_cases` and `platt_calibrators` + 2-stage `thresholds` to `export_bundle`.

- [ ] **Step 4: Run full local test suite**

Run: `pytest tests/ -v`
Expected: PASS (100% green across `test_schema`, `test_labels`, `test_curvature`, `test_past_features`, `test_e2_features`, `test_eval`, `test_webapp_export`).

- [ ] **Step 5: Verify ownership & commit**

Run: `python scripts/check_ownership.py --member 김태형 --owner-integration && git add scripts/run_pipeline.py tests/test_schema.py && git commit -m "feat(track3): run_pipeline 계약 정합·메모리 스트리밍·전면 val_freeze 리팩터링"`
Expected: Exit code 0.

---

### Task 8: Desktop Preflight, Isolated `~/venvs/tsum` Provisioning, & RTX 5060 Sequential Execution (`val_freeze`) [Phase 3 — Neon]

**Files:**
- Read-only desktop assets: `~/26-2_PBL`, `~/pbl_data`, `~/venvs/bevtraj`
- Produce (desktop `~/tsum_data` + repo deliverables): `results/tables/model_*.{csv,md}`, `results/tables/error_*.csv`, `results/figures/{pr_curves*,fp_comparison*,cases/*.png}`

- [ ] **Step 1: Desktop SSH preflight (`100.75.146.106` → `wsl -d Ubuntu-26.04`)**

Inspect `~/pbl_data/runs/a1-e2-alarm-val/score/sehyun_1130/어려운음성목록.csv` (headers, 4,484 rows, 110 `lane_encroachment` samples, any generation script/`candidates.csv`), verify existing PBL alarm CSV filenames and `~/pbl_data/cache/mf-a45ff522/train-{0,1,2,3}` + `~/pbl_data/av2/mf/train`. If a `lane_encroachment` script exists, sync `_detect_lane_encroachments` in `src/tsum/labels/extract.py` and re-run `pytest tests/test_labels.py`.

- [ ] **Step 2: Sync repo on desktop & provision `~/venvs/tsum`**

Run on desktop WSL:
`cd ~/26-2_TSUM && git pull --rebase origin main && bash scripts/setup_desktop_env.sh && ~/venvs/tsum/bin/pytest tests/ -v`
Expected: `tsum env OK` and all unit tests pass.

- [ ] **Step 3: Run sequential pipeline stages up to `train_lgbm_dev` (with `nohup` logs under `~/tsum_data/logs/`)**

1. `~/venvs/tsum/bin/python scripts/run_pipeline.py --stage labels --config configs/default.yaml` → verify `~/tsum_data/labels/val_parity.json` (`passed: true`, `labels` & `crossing` `>= 0.99`) and `train-0..3` ROI 100% event coverage.
2. `~/venvs/tsum/bin/python scripts/run_pipeline.py --stage m4_past --config configs/default.yaml` → verify `eval/val/m4/alarm_m4_s{0,1,2}.csv` and `features/past/features_past_*.parquet`.
3. `bash scripts/check_gpu_idle.sh && ~/venvs/tsum/bin/python scripts/run_pipeline.py --stage e2_m6a --config configs/default.yaml` → verify `runs/m6a/m6a_metrics.json` has `best_epoch > 0` across seeds and `eval/dev/alarm_m3_dev_s{0,1,2}.csv` exists.
4. `~/venvs/tsum/bin/python scripts/run_pipeline.py --stage train_lgbm_dev --config configs/default.yaml` → inspect `~/tsum_data/eval/dev_selection_lock.json` (`selected_m6`, `PR-AUC_env`, `Op-HighRecall`, `Op-Balanced`, Platt `a > 0`).

- [ ] **Step 4: Single-shot `val_freeze` & `post_analysis`**

1. `~/venvs/tsum/bin/python scripts/run_pipeline.py --stage val_freeze --config configs/default.yaml` (single shot; verify `val_freeze_summary.json` and `results/tables/model_*.{csv,md}` + `results/figures/{pr_curves*,fp_comparison*}`).
2. `~/venvs/tsum/bin/python scripts/run_pipeline.py --stage post_analysis --config configs/default.yaml` (verify `results/tables/error_*.csv`, `results/figures/cases/*.png`, and `~/tsum_data/webapp_bundle/webapp_bundle.json`).

- [ ] **Step 5: Verify deliverables, ownership guard, & commit**

Run: `python scripts/check_ownership.py --member 김태형 --owner-integration && git add results/tables/model_*.csv results/tables/model_*.md results/tables/error_*.csv results/figures/ && git commit -m "results: mf_val 단일 동결 평가 표·PR 곡선·오류 분석 사례 산출물 확정"`
Expected: Exit code 0, zero binary/data/bundle files tracked.

---

### Task 9: Mentee Presentation Handover Briefing & Final End-to-End Verification [Phase 3 — Neon + Hydrogen]

**Files:**
- Create: `docs/final-presentation-briefing.md`

- [ ] **Step 1: Author `docs/final-presentation-briefing.md`**

Include:
1. 3-stage research evolution (`pbl` 10월 9종 탐색·`best_epoch=0` 교훈 → `26-2_PBL` AV2 BEV E2 → `26-2_TSUM` 인과적 곡률 보정 + 이진 분류).
2. Final frozen `mf_val` summary table (`M1`–`M6` + ROI/no-OOF ablations + `Oracle` + 95% bootstrap CI + straight/curve breakdown + honest caveats: GT past input, E2 `mf_val` early-stopping, `101..109` end-frame contraction, `5°` curve provenance).
3. Offline demo guide pairing `pbl/outputs/carla_cutin/carla_bev_only.mp4` (`예고·무음` vs `진입 확인` + `30 m IPM`) with the local `webapp/` (`python -m http.server` + `webapp_bundle.json` 2-stage thresholds).
4. Defense Q&A bank + mentee presentation role & backup allocation (covering 김영진 potential `12/22` absence) + `AV2_ATTRIBUTION`.

- [ ] **Step 2: Final verification (tests, ownership guard, offline webapp smoke check)**

Run:
```bash
pytest tests/ -v
python scripts/check_ownership.py --member 김태형 --owner-integration
```
Expected: All unit/integration tests pass, ownership guard exit 0, `git status` shows no forbidden binaries/bundles.

- [ ] **Step 3: Commit & push to `origin main`**

Run: `git add docs/final-presentation-briefing.md && git commit -m "docs: 최종 동결 결과·웹앱 시연·멘티 발표 인수인계 브리핑 작성" && git pull --rebase origin main && git push origin main`
Expected: Clean push to `origin main`.
