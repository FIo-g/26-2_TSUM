# T-SUM 프로젝트 AI 작업자 규약 (`AGENTS.md` / `CLAUDE.md`)

> 본 문서(`AGENTS.md`, `CLAUDE.md`)는 모든 AI 코딩 에이전트와 팀원이 동일한 규칙으로 무지연 협업하기 위한 **단일 진실 소스**다. 두 파일은 항상 바이트 단위로 동일해야 한다(Windows 호환을 위해 심볼릭 링크 금지).

---

## 1. 세션 시작 필수 신원 확인 게이트

세션 시작 시 현재 작업 중인 팀원이 명시되지 않았으면, **코드를 읽거나 수정하기 전에 반드시 아래 문장을 그대로 질문해 작업자를 확정한다.**

```text
현재 작업 중인 팀원이 누구인가요? (권세현 / 김영진 / 김태형 / 오준수 / 이제원)
```

확인된 1인의 **배타적 소유 경로** 안에서만 파일을 생성·수정·삭제할 수 있다.

---

## 2. 저장소 소유권 잠금 (Owner-Only Lock)

저장소 소유자 **김태형 (Track 3)** 만이 아래 거버넌스·공통 계약 파일 및 **`main` 직결 푸시 규약 자체**를 수정할 수 있다. 다른 트랙 작업자는 해당 파일을 절대 수정하지 않는다.

- `AGENTS.md`, `CLAUDE.md`
- `scripts/check_ownership.py`
- `src/tsum/schema.py` (공통 스키마 확장이 필요할 때는 Track 3와 합의하에 기본값 포함 하위 호환 추가만 허용)
- `configs/default.yaml`, `pyproject.toml`, `.gitignore`
- 동결된 패키지 마커: `src/tsum/__init__.py`, `src/tsum/labels/__init__.py`, `src/tsum/features/__init__.py`, `src/tsum/models/__init__.py`, `src/tsum/eval/__init__.py`, `src/tsum/sota/__init__.py`

### 오너 일괄 통합 예외 (Owner Full-Integration Mode)

`2026-12-21` 본선 발표 직전 최종 통합·SOTA 비교·`M6-v2` 마무리 기간에 한해 저장소 소유자 **김태형 (Track 3)** 은 `python scripts/check_ownership.py --member 김태형 --owner-integration` 모드로 Track 1~5 전 경로와 `docs/superpowers/`, `docs/final-presentation-briefing.md`를 일괄 수정·구현할 수 있다. 이 모드에서도 대용량 바이너리·데이터·임의 CSV·`*_bundle.json` 차단 규칙과 아래 Track 1~5 배타 소유 표 기록은 예외 없이 유지한다.

---

## 3. Track 1~5 배타적 파일 소유권 표

| 트랙 | 담당 팀원 | 배타적 소유 경로 (수정 허용 범위) |
|---|---|---|
| **Track 1** | 권세현 | `src/tsum/labels/extract.py`, `src/tsum/labels/split.py`, `src/tsum/eval/error_taxonomy.py`, `tests/test_labels.py`, `results/tables/error_*.csv` |
| **Track 2** | 김영진 | `src/tsum/features/curvature.py`, `src/tsum/features/past_features.py`, `src/tsum/features/past_features_v2.py`, `src/tsum/features/e2_features.py`, `src/tsum/models/m4_rule.py`, `src/tsum/models/m6_mlp.py`, `tests/test_curvature.py`, `tests/test_past_features.py`, `tests/test_e2_features.py` |
| **Track 3** | 김태형 | `AGENTS.md`, `CLAUDE.md`, `.gitignore`, `pyproject.toml`, `configs/default.yaml`, `src/tsum/__init__.py`, `src/tsum/labels/__init__.py`, `src/tsum/features/__init__.py`, `src/tsum/models/__init__.py`, `src/tsum/eval/__init__.py`, `src/tsum/sota/__init__.py`, `src/tsum/sota/simpl_adapter.py`, `src/tsum/schema.py`, `scripts/check_ownership.py`, `scripts/setup_desktop_env.sh`, `scripts/setup_simpl_env.sh`, `scripts/check_gpu_idle.sh`, `scripts/run_pipeline.py`, `scripts/run_m6_v2.py`, `scripts/run_m6_v3.py`, `scripts/run_simpl_benchmark.py`, `tests/test_schema.py`, `tests/test_simpl_benchmark.py`, `results/tables/opensource_*.csv`, `results/tables/opensource_*.md`, `results/figures/opensource_*` |
| **Track 4** | 오준수 | `src/tsum/models/m5_lgbm.py`, `src/tsum/models/m6_stack.py`, `src/tsum/models/m6_v2.py`, `src/tsum/models/m6_v3.py`, `src/tsum/eval/metrics_adapter.py`, `src/tsum/eval/pr_curve.py`, `src/tsum/eval/operating_point.py`, `src/tsum/eval/temporal_smooth.py`, `tests/test_eval.py`, `tests/test_m6_v2.py`, `tests/test_m6_v3.py`, `results/tables/model_*.csv`, `results/tables/model_*.md`, `results/tables/stationary_fp_audit.*`, `results/figures/pr_curves*`, `results/figures/fp_comparison*` |
| **Track 5** | 이제원 | `src/tsum/webapp_export.py`, `src/tsum/eval/case_plots.py`, `webapp/index.html`, `webapp/app.js`, `webapp/style.css`, `tests/test_webapp_export.py`, `results/figures/cases/`, `results/figures/cases_v2/`, `results/figures/cases_v3/` |

---

## 4. 무지연 `main` 직결 협업 워크플로우 (Zero-PR Policy)

배타적 소유권과 Day 0 동결 `__init__.py` 구조를 전제로, 별도 PR 리뷰나 머지 대기 없이 **`main` 브랜치에 직접 커밋·푸시**한다.

커밋·푸시 전 반드시 아래 3단계를 순서대로 실행한다:

1. **소유권 가드 통과 확인**
   ```bash
   python scripts/check_ownership.py --member <이름>
   ```
2. **자기 트랙 단위 테스트 통과 확인**
   - Track 1 (`권세현`): `pytest tests/test_labels.py -v`
   - Track 2 (`김영진`): `pytest tests/test_curvature.py tests/test_past_features.py tests/test_e2_features.py -v`
   - Track 3 (`김태형`): `pytest tests/test_schema.py -v`
   - Track 4 (`오준수`): `pytest tests/test_eval.py -v`
   - Track 5 (`이제원`): `pytest tests/test_webapp_export.py -v`
3. **`main` 동기화 및 직접 푸시**
   ```bash
   git add <자기 트랙 소유 변경 파일>
   git commit -m "<type>(track<N>): <변경 요약>"
   git pull --rebase origin main && git push origin main
   ```

---

## 5. 읽기 전용 자산, 누수 방지 및 라이선스 준수

1. **읽기 전용 자산 보호**: `~/26-2_PBL`, `~/pbl_data`, `~/venvs/bevtraj`는 절대 수정하지 않는다. T-SUM 데이터·산출물은 `~/tsum_data`, 가상환경은 `~/venvs/tsum`으로 완전 격리하며 GPU 작업은 Track 3 순차 큐로 동시 1개만 실행한다.
2. **데이터 누수 및 인과성 금지**:
   - `train-0~2`(`train-fit`) 학습, `train-3`(`train-dev`) 모델/임계값 확정, `mf_val`은 `dev_selection_lock.json` 잠금 이후 최종 1회 평가 전용이다.
   - 시점 `tc`의 곡률 보정과 과거 특징 추출은 반드시 `ego_pose[:tc+1]` 및 관측 창만 참조한다.
3. **데이터 라이선스 및 대용량 파일 차단**:
   - 모든 시각화·웹앱·보고서 산출물에 `Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0` 귀속 문구를 포함한다.
   - `.npy`, `.npz`, `.parquet`, `.ckpt`, `.pkl`, `.pt`, `.pth`, `.tar`, `.txt`(가중치), `data/`, `tsum_data/`는 절대 커밋하지 않는다.
