# T-SUM `pbl` 자산 통합 · 전수 감사 결함 수정 · 전면 일괄 완주 설계서 (Revision v2)

- 작성일: 2026-12-13
- 기준 문서: [2026-12-09-cutin-false-alarm-reduction-design.md](2026-12-09-cutin-false-alarm-reduction-design.md)
- 작성자/오너: 김태형 (Track 3, 저장소 소유자)
- **상태**: 빌더 검토 반영 완료 (사용자 최종 승인 대기)
- 성격: 기존 12/09 설계서의 연구 축을 계승하되, ① 새로 추가된 `pbl` 저장소 자산 통합, ② `26-2_PBL` 12/11 전달본 및 `26-2_TSUM` 전수 감사에서 드러난 9건의 결함 수정, ③ 안 3(전면 일괄 완주) 및 Hydrogen·Neon 2모델 분업 실행 구조를 확정하는 실행 설계서.

## 표기 기준

| 표기 | 뜻 |
|---|---|
| `[사용자 결정]` | 대화에서 사용자가 직접 선택·확정한 사항 |
| `[전수 감사 확정]` | `pbl` · `26-2_PBL` · `26-2_TSUM` · 12/11 전달본 코드·영상 직접 대조로 확인한 사실 |
| `[설계자 판단, 검토 필요]` | 설계 일관성과 기한 내 완주를 위해 제안한 결정. 사용자 승인 시 확정 |
| `[원격 미확인]` | `12/13` 시점 원격 데스크톱(`100.75.146.106`) 연결 타임아웃으로 미확인. 데스크톱 온라인 즉시 1회 프리플라이트로 확정 |

---

## 1. 의도와 개정 배경 (Why)

### 1-1. 왜 12/09 설계서를 지금 개정하는가
1. **일정과 구현 공백** `[전수 감사 확정]`: 본선 발표(`12/22`) 및 실험 동결(`12/16`)까지 **3일** 남은 `12/13` 시점에 `main`에는 Track 3(김태형)과 Track 5(이제원)만 구현되어 있고, 핵심 파이프라인인 **Track 1(라벨·오류분류)·Track 2(곡률·특징·`M4`·`M6-A`)·Track 4(`M5`/`M6-B`·평가)**가 아직 비어 있다.
2. **전수 감사에서 드러난 9건의 실행 차단 결함** `[전수 감사 확정]`: 기존 12/09 계획서, `src/tsum/schema.py`, `scripts/run_pipeline.py`, `webapp/app.js`, 그리고 `26-2_PBL/전달_오준수_alarm함수_20261211.zip`(실제 `sehyun_rules/extract_labels.py` 원본 포함)을 교차 대조한 결과, 수정 없이 구현·실행하면 즉시 크래시·평가 누락·OOM·규칙 불일치가 발생하는 결함 9건이 확인됐다.
3. **`pbl` 저장소 자산의 올바른 편입** `[전수 감사 확정]`: 새로 추가된 `pbl`(`zugzwang24/pbl`, 오준수)을 `26-2_PBL`과 대조한 결과, 핵심 데이터·모델 축은 `26-2_PBL`(AV2 74,721장면 BEV 미터 좌표 + 183만 파라미터 Social-Temporal Transformer `E2`)이 압도적으로 우수하다. 반면 `pbl`은 ① `10/13` 블랙박스 단일 영상 9종 궤적 모델 비교(왜 단순 ADE/FDE와 픽셀 좌표에서 AV2 BEV + 사건 단위 오경보 저감으로 전환했는지의 서사 근거)와 ② `12/11` CARLA BEV 2단계 경고 데모 영상(`carla_bev_only.mp4`: `예고·무음` vs `진입 확인` + `30 m IPM` + `접근 후 복귀`)에서 고유 강점이 있어 이를 T-SUM 설계와 웹앱 UX에 연결한다.

### 1-2. 3단계 연구 진화 서사 (`pbl` → `26-2_PBL` → `26-2_TSUM`)
발표와 설계서 도입부를 아래 3단계 흐름으로 통일한다 `[전수 감사 확정]`:
1. **1단계 — 블랙박스 탐색 (`pbl`, 2026-10)**: 단일 블랙박스 10초 클립(`그나마.mp4`)에서 `YOLO26s`+`BoT-SORT`로 차량을 추적하고 9종 궤적 예측 모델(물리 4종 + 소형 잔차 신경망 5종)을 픽셀 ADE/FDE로 비교. 직진 단일 테스트 차량에서 `Last Position`(5.65 px)이 1위, 학습 계열 중 `Transformer residual`(6.67 px)이 1위였으며 `Linear`/`MLP`/`GRU` 일부 시드가 `best_epoch=0`으로 붕괴. 단일 장면·픽셀 좌표·단순 ADE/FDE 지표의 한계를 확인.
2. **2단계 — 대규모 BEV 궤적 예측 및 규칙 경고 (`26-2_PBL`, 2026-11~12)**: Argoverse 2 Motion Forecasting 74,721장면 BEV 미터 좌표로 전환해 주변 16대 상호작용을 반영하는 `E2` Transformer(`1,833,084` 파라미터, 3초 FDE 2.05 m vs CV 4.08 m)와 방식 (가)(E2 3초 예측 + 고정 규칙)을 완성. 오경보를 규칙 기준선 대비 73% 줄였으나(11,097 → 2,960번), 정밀도 5.6%와 곡선 오경보 57% 편중이 구조적 병목으로 확인됨.
3. **3단계 — 지도 없는 오경보 저감 이진 분류 및 2단 경고 훈련 데모 (`26-2_TSUM`, 2026-12)**: PBL에서 후속으로 미뤘던 방식 (나)(지도 라벨 기반 이진 분류기)에 **인과적 자차 곡률 보정**과 **E2 3초 예측·192d 상호작용 임베딩**을 결합해 `M1~M6` + `Oracle`을 동일 표본(`5,236,156`창)·사건 단위 `PR-AUC_env`로 공정 비교하고, `pbl`의 `carla_bev_only.mp4`가 제시한 **2단계 경고 UX(`예고·무음` vs `진입 확인`)**를 `Op-HighRecall`/`Op-Balanced` 두 운용점과 오프라인 훈련 웹앱으로 구현한다.

---

## 2. 목표, 비목표, 반목표

### 2-1. 목표
1. **소유권 통합 전환 및 무결성 유지**: `AGENTS.md`·`CLAUDE.md`·`scripts/check_ownership.py`에 오너(김태형) 일괄 통합 마무리 권한을 추가하되, 대용량 바이너리·데이터·임의 CSV 커밋 차단과 기존 Track 1~5 구조 기록은 유지한다. `[사용자 결정]`
2. **전수 감사 필수 결함 9건 완전 해소**: 라벨 추출(`extract_labels.py` 원본 정합 + `hard_negatives` 확정), `index_rows` `(row, tc, slot)` 통일, `run_pipeline.py` 계약·OOM·`val_freeze` 전면 평가·`M3` 경로 보정, 곡률 보정 발산 가드, 웹앱 임계값 숨김 버그 수정. `[전수 감사 확정]`
3. **전 트랙(Track 1~5) 구현·패치 및 오프라인 검증 완결**: Neon(계약·통합·검증) + Hydrogen 워커 4개(병렬 구현·테스트)로 모든 모듈과 단위·통합 테스트를 완료한다. `[사용자 결정]`
4. **RTX 5060 실데이터 순차 실행 및 `12/16` 이전 단일 동결(`mf_val`)**: `labels → m4_past → e2_m6a → train_lgbm_dev → val_freeze → post_analysis` 전체 실행, `M1~M6` + 절제 + `Oracle` 5개 부분집합 비교표, 시나리오 부트스트랩 95% CI, PR 곡선, 대표 오류 사례 PNG, 확률 보정 및 2단 임계값 반영 40개 시나리오 웹앱 번들을 완성한다.
5. **멘티 발표 인수인계 패키지 완결**: 본선 발표는 멘티(권세현·김영진·오준수·이제원)가 맡으므로, 최종 동결 직후 수치·구조·예상 Q&A를 한 번에 설명하는 팀원 브리핑 문서를 저장소에 정리한다.

### 2-2. 비목표 (하지 않는 것)
- `pbl`의 10초 블랙박스 픽셀 데이터나 소형 1초 궤적 모델(`GRU`/`LSTM`/`Transformer`/`Kalman CV`)을 AV2 백본 대체·추가 궤적 비교군으로 재학습하지 않는다(3일 동결 일정 내 핵심 연구 질문 집중; `Kalman CV`와 블랙박스 추적 분석은 향후 실차 적용·연구 배경 근거로만 활용).
- `pbl`의 대용량 `.mp4`(CARLA/블랙박스 영상)·`.pt`(YOLO/체크포인트) 바이너리를 `26-2_TSUM` Git 저장소에 커밋하지 않는다(발표 슬라이드/로컬 시연 자산으로 별도 참조).
- `~/26-2_PBL`, `~/pbl_data`, `~/venvs/bevtraj`, 로컬 `/Users/taehyeong/Documents/GitHub/pbl` 등 읽기 전용 자산은 어떤 경우에도 수정하지 않는다.
- 급감속(`> 3.4 m/s²`, AV2 검증 5건) 정량 모델링 및 외부 SOTA 궤적 모델 이식은 계속 제외한다.

### 2-3. 반목표 (돌아가도 실패인 경우)
1. **`mf_val` 누수**: `dev_selection_lock.json` 잠금 이전에 `mf_val` 점수로 모델·특징·하이퍼파라미터·임계값을 조정하는 경우.
2. **비인과적 입력 혼입**: `ego_pose[tc+1:]`나 미래 GT 위치를 특징·곡률·보정에 사용하는 경우.
3. **불공정 비교·오표기**: `M3+ROI`를 `M3`로 오표기하거나, 모델마다 `5,236,156` 평가 창 기준·`object_category == 0` 제외·`t_cross_44미만` 제외 기준을 다르게 적용하는 경우.
4. **대규모 실행 OOM/블로커 미조치**: 47 GiB WSL RAM / 8 GiB RTX 5060 환경에서 5개 샤드 동시 적재나 100회 순수 Python `metrics.py` 호출로 실행이 중단되어 `12/16` 동결을 놓치는 경우.
5. **발표 인수인계 공백**: 오너가 일괄 완주한 뒤 멘티들이 자기 발표 파트의 수치·근거·한계를 이해하지 못해 Q&A에 대응하지 못하는 경우.

---

## 3. 제약 조건 및 운영 규약

### 3-1. 압축 마일스톤 (`12/13 ~ 12/22`) `[설계자 판단, 검토 필요]`
- `12/13 저녁 ~ 12/14 오전`: Phase 0(계약 동결·오너 예외·데스크톱 프리플라이트) + Phase 1(Hydrogen 4워커 병렬 구현) + Phase 2(Neon `run_pipeline.py` 리팩터링·전 트랙 교차 감사·로컬 `pytest` 전량 통과).
- `12/14 오후 ~ 12/15`: Phase 3 원격 RTX 5060 `~/venvs/tsum` 구축 → `labels`(val parity 게이트) → `m4_past` → `e2_m6a` → `train_lgbm_dev`(`dev_selection_lock.json` 확정).
- `12/16` (**실험 동결일**): `val_freeze` 단일 1회 실행 → `post_analysis`(오류 집계·사례 PNG·40개 시나리오 2단 임계값 웹앱 번들) → 최종 표/그림 커밋 + 멘티 발표 브리핑 문서 완성.
- `12/17 ~ 12/21`: 멘티 중심 결과보고서·슬라이드·발표 리허설(김영진 불참 백업 분담 확정) → `12/22` 본선 발표.

### 3-2. `AGENTS.md` / `CLAUDE.md` / `check_ownership.py` 개정 규약 `[설계자 판단, 검토 필요]`
- 기존 `TRACK_OWNERSHIP`의 Track 1~5 배타 경로 매핑(및 비중첩 불변 테스트 `tests/test_schema.py`)은 **그대로 유지**한다.
- 대신 `AGENTS.md`와 `CLAUDE.md`(바이트 일치 일반 파일 유지)에 **"마감 전 오너 일괄 통합 예외: 저장소 소유자 김태형은 `12/16` 실험 동결을 위해 Track 1~5 전 경로를 통합 수정·구현할 수 있으며, 금지 파일(대용량 바이너리·데이터·임의 CSV) 차단 규칙은 예외 없이 유지한다"**를 명시한다.
- `scripts/check_ownership.py`는 `--member 김태형 --owner-integration` 플래그를 추가해 Track 1~5 합집합 경로 + `docs/superpowers/` 문서를 허용하되 `_is_forbidden()` 차단과 `..` 경로 정규화 거부(`PurePosixPath` 상위 경로 탈출 차단)는 엄격히 유지한다. (기존 `--member <이름>` 단독 호출 동작과 `test_ownership_guard_cli`는 100% 하위 호환 유지.)

### 3-3. 환경 · 라이선스 · 원격 프리플라이트
- **원격 데스크톱 (`DESKTOP-OOGAA4B`)**: Python `3.14.4`, PyTorch `2.15.0+cu134`, `lightning==2.6.6`, RTX 5060(8,151 MiB VRAM), 24코어, WSL RAM 47 GiB (`26-2_PBL/requirements.lock.txt` 실측 확인).
- `scripts/setup_desktop_env.sh`: 29행 `pip install --index-url` → `pip install --extra-index-url "$TORCH_INDEX_URL" torch`로 수정해 PyPI 의존성 해석 실패를 방지한다.
- `.gitignore`: `bundle.json`에 더해 `webapp_bundle.json`, `*_bundle.json`을 차단한다.
- **AV2 라이선스**: 모든 표·그림·웹앱·브리핑에 `"Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0"` 귀속 표기 필수.
- **원격 프리플라이트 1회 확인 항목** `[원격 미확인]`:
  1. `~/pbl_data/runs/a1-e2-alarm-val/score/sehyun_1130/어려운음성목록.csv` 실물 헤더·행 수·`reason`별 샘플 및 생성 스크립트/후보 파일(`candidates.csv`) 유무 확인 → Track 1 `lane_encroachment` 추출 규칙 100% 확정.
  2. `~/pbl_data/runs/a1-e2-alarm-val/score/` 내 기존 `M1`/`M3` 경고 CSV 실제 경로·파일명(`alarm_rule_baseline.csv`, `alarm_e2-p25-s{0,1,2}.csv`) 및 `~/pbl_data/cache/mf-a45ff522/train-{0,1,2,3}` + `~/pbl_data/av2/mf/train` 존재 확인.

---

## 4. 검토한 접근안 (Approaches) 및 모델 분업

### 4-1. 작업 범위 접근안 비교

| 구분 | 안 1: Track 3 전담 유지 | 안 2: 하이브리드 (기준 구현 확보 후 선택 병합) | **안 3 (채택): 전면 일괄 완주** |
|---|---|---|---|
| **범위** | Track 3 결함·문서만 정비하고 Track 1·2·4·5는 팀원 구현 대기 | Track 3 정비 + Track 1·2·4 기준 구현을 별도 브랜치에 확보해 팀원 진행도에 따라 선택 반영 | 오너 통합 예외로 **Track 1~5 구현·패치 + RTX 5060 실행·`mf_val` 동결·웹앱 번들까지 일괄 완료** |
| **장점** | 소유권 규약 무결, 팀원 코드 장악력 최대 | 팀원 자율성 존중 + `12/14` 실행 안전망 | `12/16` 동결 리스크 최소, 전 트랙 계약·수치 일관성 최고, 멘티가 보고서·발표에 100% 집중 가능 |
| **단점/리스크** | 기말 중 1개 트랙만 늦어져도 `12/16` 동결 실패 위험 매우 큼 | 팀원 진행분과 중복 작업 발생 가능 | 멘티 코드 작성 참여 축소 → 발표 전 수치·구조 브리핑(인수인계) 필수 |

**채택 이유** `[사용자 결정]`: `12/13` 저녁 시점에 Track 1·2·4 구현이 비어 있고 9건의 교차 트랙 계약·OOM 결함을 한 번에 맞물려 풀어야 하므로, **안 3**으로 코드·실험·웹앱을 일괄 완결하고 멘티들이 해석·보고서·발표 준비에 집중하는 편이 가장 안전하고 완성도가 높다.

### 4-2. Hydrogen · Neon 2모델 분업 설계 `[사용자 결정 + 설계자 판단]`
실제 구현 단계에서 `/swarm`을 활성화해 **Neon(코디네이터 · 설계/통합/검증)**과 **Hydrogen(병렬 구현 워커 4개)**으로 역할을 엄격 분리한다.

| 단계 | 담당 모델 | 작업 소유 범위 | 완료 기준 (Done) |
|---|---|---|---|
| **Phase 0** (직렬 선행) | **Neon** (코디네이터) | `AGENTS.md`/`CLAUDE.md`/`check_ownership.py` 오너 예외, `schema.py` 계약 동결, `setup_desktop_env.sh`/`.gitignore` 수정, 데스크톱 프리플라이트(가능 시) | `pytest tests/test_schema.py` 통과, 모든 인터페이스 계약 고정 |
| **Phase 1-H1** (병렬) | **Hydrogen (`track1`)** | `src/tsum/labels/{extract.py, split.py}`, `src/tsum/eval/error_taxonomy.py`, `tests/test_labels.py` | 원본 `extract_labels.py` 정합, ROI 누락 에러·분할 비겹침·오류분류 테스트 통과 |
| **Phase 1-H2** (병렬) | **Hydrogen (`track2`)** | `src/tsum/features/{curvature.py, past_features.py, e2_features.py}`, `src/tsum/models/{m4_rule.py, m6_mlp.py}`, `tests/test_{curvature,past_features,e2_features}.py` | 인과성·`|kappa*x|` 가드·티터치·`TrajModel` 계약·3-fold OOF·`best_epoch>0` 테스트 통과 |
| **Phase 1-H3** (병렬) | **Hydrogen (`track4`)** | `src/tsum/models/{m5_lgbm.py, m6_stack.py}`, `src/tsum/eval/{metrics_adapter.py, pr_curve.py, operating_point.py}`, `tests/test_eval.py` | 고속 `PR-AUC_env`와 `metrics.py` 100% 일치 테스트, 2단 운용점 잠금, 부트스트랩 CI, 확률 보정, 표/차트 통과 |
| **Phase 1-H4** (병렬) | **Hydrogen (`track5-docs`)** | `webapp/app.js`, `webapp/index.html`, `src/tsum/webapp_export.py`, `src/tsum/eval/case_plots.py`, `tests/test_webapp_export.py`, 설계서/문서 수치 정정 | `app.js` 임계값 표시 버그 수정 + 2단 운용점(예고/확정) UX, `case_plots.py` 겹침 수정, 테스트 통과 |
| **Phase 2** (직렬 통합) | **Neon** (코디네이터) | `scripts/run_pipeline.py` 전면 리팩터링(계약·OOM·`val_freeze` 전면 평가·`M3` 경로) + H1~H4 코드·누수·계약 교차 리뷰 + end-to-end Mock 파이프라인 테스트 | 전 트랙 `pytest tests/ -v` 그린, `run_pipeline.py --stage all` Mock E2E 완주 |
| **Phase 3** (원격 실행) | **Neon** (모니터링·검증) | RTX 5060 `~/venvs/tsum` 세팅 → 순차 실행 큐(`labels`→`post_analysis`) → `mf_val` 단일 동결 → 결과 커밋 및 멘티 발표 브리핑 작성 | `val_freeze_summary.json`, `results/tables/model_*.{csv,md}`, `error_*.csv`, `results/figures/`, `webapp_bundle.json`, 브리핑 문서 완결 |

*(참고: `/swarm` 없이 단일 세션으로 진행할 경우에도 동일한 Phase 0→1→2→3 구조와 파일 소유 분리를 그대로 유지하며, Hydrogen 워커는 병렬 서브에이전트로 대체할 수 있다.)*

---

## 5. 상세 기술 계약 및 결함 수정 명세

### 5-1. `index_rows` 및 평가 창 규약 단일화 `[전수 감사 확정 + 설계자 판단]`
- **PBL 원본 (`alarm_pred.py`)**: `index.npy`는 `(row, t0, slot)` (`t0 ∈ [0, 90]`, `tc = t0 + OBS_STEPS - 1 = t0 + 19`).
- **T-SUM 내부 표준**: `_build_roi_index`, `build_past_feature_table`, `extract_e2_features_and_embeddings`의 `index_rows`는 모두 **`(row, tc, slot)` (`tc ∈ [19, 109]`)**로 통일한다(`t0 = tc - OBS_STEPS + 1`). 계획서 Task 4 테스트의 잘못된 `tc=10`은 `tc=29` 등 유효 프레임(`>= 19`)으로 수정한다.
- **`_build_val_eval_keys` 버그 수정**: `t_arr.min(initial=0) == 0` 조건을 제거하고 PBL `index.npy`의 col 1을 무조건 `t0`로 간주해 `tc = t0 + OBS_STEPS - 1`로 변환한다. 또한 Python 524만 튜플 루프를 제거하고 NumPy/Pandas 인덱싱으로 벡터화하며, 실실행 시 `index.npy`가 없으면 조용한 폴백 대신 즉시 `FileNotFoundError`를 발생시킨다.
- **`_build_roi_index` BEV 마스크 정합**: `obs_count >= 10` 계산 시 raw `valid`가 아닌 PBL과 동일한 **BEV `obs_mask` (`0 <= x <= 50, |y| <= 15`)**를 적용하고, `cfg["roi"]` (`x_min, x_max, y_abs`)를 `schema.py` 하드코딩 대신 설정값에서 전달받도록 연결한다.
- **ROI 커버리지 불변 게이트 정의 (`[설계자 판단, 검토 필요]`)**:
  - `rules.py`는 `0 <= x <= 30, |y| <= 8`을 `t_cross` 시점에만 적용하므로, 추월 끼어들기 등은 `[t_cross - 25, t_cross - 1]` 초기에 `x < 0` 또는 `x > 35`에 있을 수 있다.
  - 따라서 `build_train_fit_dev_splits`의 하드 게이트(`ValueError`)는 **`train-fit`·`train-dev`의 모든 비조각 `cut_in` 사건이 `[t_cross - 25, t_cross]` 내에 최소 1개 이상의 유효 ROI 창을 포함하는지(사건 단위 커버리지 100%, ROI로 인한 사건 미탐 0건)**로 고정한다. 프레임 단위 커버리지는 `roi_coverage_report.json`에 참고 지표로 기록한다.
  - **누수 방지**: `cfg["roi"]` 경계(`0.0 <= x_tc <= 35.0, |y_tc| <= 8.0`)는 `train-fit`/`train-dev`에서만 확정하고 **`mf_val` 결과를 보고 절대 확장·조정하지 않는다**(`mf_val` ROI 커버리지는 `val_freeze` 감사 로그로만 기록).

### 5-2. 라벨 추출 (`Track 1`) · `hard_negatives` · Mock 정합 `[전수 감사 확정]`
- **`extract_scenario_labels` 원본 정합 (`26-2_PBL/전달_오준수_alarm함수_20261211.zip` `extract_labels.py` 기준)**:
  - `speed`: `np.hypot(g.velocity_x, g.velocity_y)` 사용(Mock/구형 파일에 `velocity_x/y`가 없을 때만 안전 폴백).
  - `opposite`: 지도 차로 접선각 기준 `angle = _angle_diff(h, lane_dir)`가 유한하면 `angle > π/2`, 아니면 `_angle_diff(h, ego_h) > π/2`.
  - `label_track`: 반드시 `lat=a["s"]` (`s_raw`)와 `inter=a["inter"]`를 전달한다.
  - `frag_rows` (`track_fragment_라벨분.csv`): `labels.csv`에 포함된 `cut_in` + `cut_in_ambiguous` 중 `object_category == 0` 차량을 기록한다(`mf_val` 24대 = 23 + 1).
- **`hard_negatives` 추출 규칙 및 패리티 폴백 (`[설계자 판단, 검토 필요]`)**:
  - `crossing`: `rejected`의 `crossing_traffic` · `crossed_through` (`mf_val` 4,374대).
  - `lane_encroachment`: 기존 12/09 계획의 `left_within_1s`(실제 `rejected`에 없음) 오류를 폐기한다. 원격 데스크톱 프리플라이트에서 `sehyun_1130/어려운음성목록.csv`(4,484대 = `crossing` 4,374 + `lane_encroachment` 110)의 생성 스크립트나 `candidates.csv` 매핑이 확인되면 1:1로 복제한다.
  - **생성 스크립트 부재 시 폴백 규약**: `verify_val_parity`의 하드 게이트(`>= 0.99`)는 **`labels_v0.3.1.csv`(`cut_in`)**와 **`hard_negatives` 중 `crossing` 부분집합(4,374대)**에 엄격 적용한다. `lane_encroachment`(110대, 전체의 2.45%)는 데스크톱 CSV 110대 패턴을 반영한 결정적 기하 규칙(인접 차로에서 경계 근접/일시 침범 후 복귀)으로 `train-0~3` 학습용 하드네거티브를 생성하고 패리티 수치를 경고 로그로 남기며, **`mf_val` 공식 채점에는 항상 동결된 원본 `sehyun_1130/어려운음성목록.csv`를 그대로 사용**한다.
- **`schema.py` Mock 보강**: `_write_av2_scenario`가 `velocity_x`, `velocity_y` 컬럼을 실제 AV2 MF parquet과 동일하게 생성하도록 하위 호환 추가한다.
- **시그니처 통일**:
  - `verify_val_parity(extracted_csv, reference_csv, *, min_score=0.99, strict=False, extracted_hardneg_csv=None, reference_hardneg_csv=None) -> dict`
  - `classify_error_and_success_cases(shard_path, labels_csv, hardneg_csv, m3_alarm_csv, m6_alarm_csv, m6_prob_parquet, out_tables_dir, *, exclude_csvs=None, t_cross_min=T_CROSS_MAIN_MIN, exclude_fragments=True) -> tuple[Path, Path]`

### 5-3. 인과적 곡률 보정 (`Track 2`) 및 기하·통계 일관성 `[전수 감사 확정 + 설계자 판단]`
- **`estimate_ego_kinematics(ego_pose, tc, window_steps=10)`**:
  - 오직 `ego_pose[max(0, tc - window_steps) : tc + 1]`만 참조(엄격 인과성; 비유한 `ego_pose` 행은 제외).
  - `v_ego < 1.5 m/s`이면 `kappa = 0.0`. 그 외 **`kappa = clip(omega_ego / v_ego, -0.05, 0.05)`** (`R_min = 20 m`, `webapp_export.py`와 통일).
- **`to_curved_lateral(x, y, kappa)` 매끄러운 원호 공식 유지 (`[설계자 판단, 검토 필요]`)**:
  - `|kappa| < 1e-4`: 수치 안정성을 위해 테일러 2차 근사 `y - 0.5 * kappa * x^2` 적용(경계 `|kappa|=1e-4, x=35 m`에서 오차 `< 0.2 mm`).
  - `|kappa| >= 1e-4`: `|kappa| <= 0.05`(`R >= 20 m`) 범위에서 정확한 원호 공식(`R = 1/kappa`, `r_dist = hypot(x, y - R)`, `kappa > 0`이면 `R - r_dist`, `kappa < 0`이면 `r_dist + R`)은 ROI(`|y| <= 8 m`, `x >= 0`) 전역에서 특이점 없이 `C^∞` 매끄럽고 선형(`O(x)`)으로만 증가한다. `|kappa * x|` 구간 분기(포물선 전환 시 `+2.24 m` 불연속 점프 발생)를 두지 않고 전 구간 원호 공식을 그대로 사용한다.
- **곡선 장면 정의 통일**: `26-2_PBL/scripts/alarm_score.py:155`와 동일하게 **`49`스텝(4.9초) 창 `max(|Δheading|) >= 5.0°`**로 `webapp_export.py`·`error_taxonomy.py`·`operating_point.py`를 모두 통일한다(기존 `5°` 기준의 출처 주석도 보고서에 유지).
- **AV2 끝프레임(`101..109`) 수축 주의**: `past_features.py`의 속도·가속도 이상치는 NaN/Inf 없이 유한값 처리하고, 최종 오류 분석에 `101..109` 구간 오경보 여부를 함께 점검한다.

### 5-4. `E2` 추론 · `M4`/`M3-dev` · `M6-A` OOF · 메모리 안전 규약 `[전수 감사 확정 + 설계자 판단]`
- **`TrajModel` 로드 및 입력 계약**:
  - `best.ckpt`의 `hyper_parameters["cfg"]`로 `TrajModel(cfg)`를 생성해 `persistent=False`인 `input_scale` 버퍼를 복원하고, `state_dict`의 `model.` 접두사를 제거해 로드한다. `model.eval()` + `torch.inference_mode()` 필수.
  - 이웃 선택(`K=16, r <= 30 m`)은 `26-2_PBL/bevtraj/dataset.py:35-38`과 동일하게 **`object_category == 0` 이웃을 포함**하고 `time_pad[agent_pad, -1] = False`를 적용한다.
  - 192d 임베딩 `tokens[:, 0]`은 `e2-p25-s0`의 `model.social` 출력 `[:, 0]`(또는 `model.head` forward pre-hook)에서 `float16`으로 추출한다.
- **`E2_FEATURE_COLS` (16개) 확정 규칙**:
  - `min_abs_y_curv_pred`, `min_dist_to_bound_pred`: **25스텝(2.5초 인지반응 구간)** 기준.
  - `y_curv_pred_{1s,2s,25s,3s}`: 좌/우 대칭성을 위해 **절댓값 `|y_curv_pred|`** 저장(`design.md:240`과 일치).
  - `t_cross_pred == 31`(예측 경계 미통과) 시 유한 기본값: `x_at_cross_pred = x_tc`, `stay_ratio_after_cross = 0.0`.
- **`M1`·`M2`·`M3`·`M4`·`Oracle` 3시드 집계 및 재생성 규약 (`[전수 감사 확정 + 설계자 판단]`)**:
  - `m4_rule.py`는 `alarm_from_prediction` 호출 전 PBL `alarm_score.py:70`과 동일하게 `PAST`에 BEV `obs_mask`를 적용(범위 밖 `np.nan`)한다.
  - **공정 절제를 위한 시드별 독립 평가**: `M3`와 `M4`·`M3+ROI`·`M4+ROI` 비교 시 앙상블 분산 감소와 곡률/ROI 효과가 섞이지 않도록, `m4_rule.py`는 `e2-p25-s0, s1, s2` **각 시드별 경고 CSV**(`alarm_m3_s{0,1,2}.csv`, `alarm_m3_roi_s{0,1,2}.csv`, `alarm_m4_s{0,1,2}.csv`, `alarm_m4_roi_s{0,1,2}.csv`)를 생성하고 `val_freeze`에서 **3시드 개별 채점의 평균 ± 표본 표준편차**를 보고한다(PBL `M3` `86.0% / 2,960 FP`와 100% 동일 규약).
  - **`M1`/`M2`/`Oracle`/`Oracle+y_curv` 소스 통일**: `val`에서 기존 PBL 경고 CSV(`alarm_rule_baseline.csv`, `alarm_cv.csv`, `alarm_gt.csv`, `alarm_e2-p25-s{0,1,2}.csv`)가 확인되면 그대로 재사용하고, 부재 시 `m4_rule.py`가 `26-2_PBL/scripts/alarm_score.py:75-134`와 동일한 규약으로 결정적 재생성한다(`Oracle` 및 `Oracle+y_curv`의 `FUT`는 `steps >= 110` 또는 `~valid`만 `np.nan` 처리하며 `obs_mask`는 `PAST`에만 적용 — PBL `Oracle` `83.5% / 986 FP / 2.21 s`와 완전 일치).
  - `train-3`(`train-dev`)에 대해서는 `e2_features.py` 추론 시 3시드 예측을 재사용해 `eval/dev/alarm_m3_dev_s{0,1,2}.csv`를 생성하고 3시드 평균 재현율 `dev_m3_recall`을 산출한다(이로써 `_run_train_lgbm_dev`의 `alarm_m3_dev.csv` 부재 크래시 완전 해소).
- **47 GiB RAM / 8 GiB VRAM OOM 방지**:
  - `run_pipeline.py`의 `resolved_cfg["pbl"]`에 확장된 절대경로(`repo_dir`, `data_root`, `sehyun_dir`, `cache_dir`, `av2_dir`, `alarm_val_dir`, `e2_ckpts`)를 모두 주입한다.
  - `_run_e2_m6a`는 샤드별 병합 직후 `merged_parts` 메모리를 즉시 해제(`del`)하고 `fit_emb.npy`/`dev_emb.npy`/`val_emb.npy`를 디스크에 memmap으로 저장한다.
  - `train_m6a_oof_and_predict`는 `hardneg_fit_csv`와 `neg_ratio`(기본 20)를 받아 각 fold 학습 시 **`cut_in_ambiguous` 차량 제외 + 양성 100% + `hard_negatives` 핵심 구간 100% + 일반 음성 층화 서브샘플링**으로 CPU 미니배치 스트리밍 학습하고, OOF·`dev`·`val` 추론은 전체 ROI 행에 배치 실행한다. 시드별 `best_epoch > 0` 여부를 메트릭 JSON에 기록한다(`pbl` 교훈).
  - `run_pipeline.py`는 `train_m6a_oof_and_predict`의 반환 딕셔너리 경로(`oof_fit`, `pred_dev`, `pred_val`)를 매니페스트/JSON으로 기록해 그대로 소비한다(하드코딩 파일명 제거).

### 5-5. `dev_selection_lock.json`, 고속 `PR-AUC_env`, `val_freeze` 전면 평가 (`Track 4` + `Track 3`)
- **`dev_selection_lock.json` 고정 스키마 및 엄격 단조 보정 (`[설계자 판단, 검토 필요]`)**:
  - `selected_m6` (`"m6a"` | `"m6b"`), `target_high_recall` (`max(0.80, dev_m3_recall)`), `dev_m3_recall`, `pr_auc_env` (`m5`, `m6a`, `m6b`, `m6b_no_oof`), `thresholds` (`{model: {"op_high_recall": float, "op_balanced": float}}`), `platt_calibrators` (`{model: {"a": float (> 0), "b": float}}`).
  - **보정 규약 (비단조 Isotonic 배제)**: Isotonic 회귀는 계단형 비단조(동률 붕괴)로 잠긴 임계값 경보를 뒤바꿀 수 있으므로 **사용하지 않는다**. 대신 원본 비율 `train-dev`에 적합하되 **`a > 0`을 강제한 엄격 단조 Platt 스케일링(`sigmoid(a * logit(p) + b)`)**만 사용한다.
  - **원확률 vs 보정확률 저장 경계**: `val_m5_prob.parquet` · `val_m6_prob.parquet`에는 **원확률(raw `prob`)**을 저장해 `val_freeze`의 `PR-AUC`/`ROC-AUC`/`PR-AUC_env`와 `case_plots.py`(원확률 + 원임계값 2선)의 수학적 일관성을 유지한다. Platt 보정은 **`webapp_export.py`의 표시 계층에만 적용**하며(`prob_cal = platt(prob_raw)`, `thresholds_cal = platt(thresholds_raw)`), `a > 0` 엄격 단조성 덕분에 `prob_cal >= thresholds_cal` 경보는 `val_freeze` 원경보와 비트 단위로 100% 일치한다.
- **고속 `PR-AUC_env` (`pr_curve.py`)**:
  - `metrics_adapter.py`는 실제 `sehyun_1130/metrics.py`가 제너레이터를 못 받는 제약을 고려해 항상 `list[dict]`로 전달하고 `precision`/`recall`의 `None`을 안전 처리한다.
  - `pr_curve.py`는 524만 행을 100회 Python dict로 만들지 않고, `prob >= min_tau` 활성 행만 트랙별 정렬 배열로 인덱싱해 `metrics.py`와 수학적으로 100% 동일한 에피소드 병합·어려운 음성 집계·리드타임을 고속 스윕한다(단위 테스트에서 `metrics.py::evaluate()` 출력과 전 임계값 비트/수치 완전 일치 검증).
  - `monotone_pr_auc`: `n_ep == 0` 점을 제외한 뒤 `r_sorted[0] > 0`이면 `(0.0, p_env[0])`을 선두에 추가해 `[0, R_max]` 사다리꼴 적분한다.
- **`_run_val_freeze` 전면 평가 및 산출물**:
  - `dev_selection_lock.json` 잠금 검증 후 **단 1회** 실행하며 아래 전체 매트릭스를 산출한다:
    - **모델**: `M1(규칙)`, `M2(CV+규칙)`, `M3(PBL E2 3시드 평균)`, `M3+ROI`, `M4(E2+y_curv)`, `M4+ROI`, `M5(Past-Only LGBM @ Op-HighRecall / Op-Balanced)`, `M6(선정 모델 @ Op-HighRecall / Op-Balanced)`, `M6-B(no OOF 절제)`, `Oracle(GT+규칙)`, `Oracle+y_curv`.
    - **부분집합 5종**: `main`(176건), `straight`(148건), `curve`(28건), `le20m`(89건, 재현율·리드타임만), `tcross_25_43`(71건, 재현율·리드타임만).
    - **지표**: Event Recall/Precision/F1, False Alarm Episodes, Lead Time(평균·중앙값), Hard-Negative FP(`crossing`/`lane_encroachment` 분리), `PR-AUC_env`, `Recall@FP={1000,1500,2960}`, 프레임 `PR-AUC`/`ROC-AUC`, 시드 편차, **시나리오 단위 부트스트랩 95% 신뢰구간(CI)**(`main`, `curve` 포함).
  - 최종 표·차트는 `tsum_root/eval/val/` 기록과 함께 저장소 제출 경로(`results/tables/model_*.{csv,md}`, `results/figures/{pr_curves*,fp_comparison*}`)로 내보낸다.
- **`_run_post_analysis` `M3` 기준 단일화 (`[설계자 판단, 검토 필요]`)**:
  - `alarm_m3_roi.csv`로의 오폴백을 삭제하고, 단일 궤적 사례 분석(`error_taxonomy.py`, `case_plots.py`, `webapp_export.py`)의 `M3` 기준은 **PBL `s0` 단일 시드(`alarm_e2-p25-s0.csv` / `alarm_m3_s0.csv`, 192d 임베딩 시드 및 PBL `REPORT.md` 붙임 4와 동일)**로 단일 고정한다(`M1`은 `alarm_rule_baseline.csv` 고정). 시나리오 부트스트랩 95% CI도 `M3`/`M4`에 대해 `s0` 기준 CI와 3시드 평균 ± 표본 표준편차를 병기한다.

### 5-6. `Track 5` 웹앱 2단 경고 UX (`carla_bev_only.mp4` 연계) 및 사례 그림 수정
- **`webapp_export.py`**:
  - `models_info[name]`에 `thresholds: {"high_recall": float, "balanced": float}`(하위 호환 `threshold` 유지)을 저장한다.
  - **메모리 최적화**: 먼저 40개 시나리오를 층화 추출한 뒤, 선택된 `40개 seq_id`로만 `M1/M3/M5/M6` 예측표를 필터링·정규화한다(2,100만 행 전체 문자열 스캔 제거).
  - `MIN_REVEAL_STEPS`를 `min(20, n_steps - 1 - t_ref)`(최소 10프레임 = 1.0초)로 완화해 `t_cross ∈ [90, 99]` 끼어들기 사례가 후보에서 빠지지 않게 한다.
  - `M5`/`M6`에는 `train-dev` 엄격 단조 Platt 보정 확률(`prob_cal`)과 동일 변환된 2단 임계값(`thresholds: {"high_recall": cal(tau_hr), "balanced": cal(tau_bal)}`)을 저장하고, `pred.alarm`에는 주 기준 운용점인 **`Op-HighRecall`** 경보를 담아 `val_freeze`와 100% 일치시킨다.
- **`webapp/app.js` & `webapp/index.html`**:
  - `app.js:79`의 `!pred.alarm` 버그를 수정해 `pred.alarm` 존재 여부와 무관하게 `info.thresholds` / `info.threshold` 기준선과 범례 수치가 항상 렌더링되게 한다.
  - `carla_bev_only.mp4`의 2단 UX에 맞춰 타임라인에 **`예고(Op-HighRecall)`**와 **`확정(Op-Balanced)`** 두 기준선을 함께 표시한다. `judgeModel`과 세션 요약표의 기본 판정은 주 벤치마크 운용점인 **`Op-HighRecall`(예고)**을 사용하되, 라운드 결과 패널에 `Op-Balanced`(확정) 발동 여부 배지(예: `예고 O · 확정 X [접근 후 복귀 억제]`)를 함께 표시해 2단 경고 효과를 직관적으로 보여 준다.
- **`case_plots.py`**:
  - `M1/M3 alarm` 텍스트 위치를 그래프 상단 내부로 옮겨 y축 눈금 겹침을 해소하고, `M5`/`M6` 확률 패널에 `Op-HighRecall`/`Op-Balanced` 수평선을 추가한다.

---

## 6. 빌더에게 남기는 사항 (계획·구현 시 자율 판단 범위)

아래 세부 구현은 본 설계의 계약·누수 방지·일정을 해치지 않는 범위에서 빌더가 직접 결정한다.
1. `pr_curve.py` 고속 벡터화 엔진 내부 자료구조 및 `operating_point.py` 부트스트랩 반복 수(예: 1,000회).
2. `m5_lgbm.py`, `m6_stack.py`, `m6_mlp.py`의 세부 하이퍼파라미터(`train-fit` 학습 / `train-dev` 검증 범위 내).
3. `past_features.py`의 `steps_since_reversal` 미반전 기본값(예: `OBS_STEPS = 20.0`) 등 세부 결측 처리.
4. `webapp/`의 2단 임계값 선 색상·토글·결과 텍스트 미세 레이아웃.
5. `results/` 최종 산출물과 멘티 발표 브리핑 문서(`docs/final-presentation-briefing.md` 등)의 구성 형식.

---

## 7. 검토 체크리스트 (사용자 확인 항목)

1. **`AGENTS.md` 오너 일괄 통합 예외**: `TRACK_OWNERSHIP` 5트랙 표는 유지하고 김태형 오너에게 `--owner-integration` 통합 실행 권한을 추가하는 방식 `[설계자 판단, 검토 필요]`.
2. **`pbl` 자산 활용 선**: 10월 9종 비교는 서사·검증 근거로, `carla_bev_only.mp4`는 발표 시연 및 웹앱 2단 임계값(`Op-HighRecall` 예고 / `Op-Balanced` 확정) UX 통일에 활용하되 `pbl` 소형 궤적 모델 재학습은 비목표로 유지 `[설계자 판단, 검토 필요]`.
3. **곡률 클립 통일**: `|kappa| <= 0.05` (`R_min = 20 m`) 및 `|kappa| >= 1e-4` 전 구간 매끄러운 원호 공식 유지로 `curvature.py`와 `webapp_export.py` 통일 `[설계자 판단, 검토 필요]`.
4. **빌더 검토로 추가 확정한 기술 규약 4건** `[설계자 판단, 검토 필요]`:
   - ROI 하드 게이트는 `train-fit/dev` **사건 단위 100% 커버리지**(프레임 커버리지는 리포트만, `mf_val`로 ROI 확장 금지).
   - `M3`/`M4`/`M3+ROI`/`M4+ROI`는 **3시드 개별 채점 평균 ± 표준편차**로 공정 대조하고, `post_analysis` 단일 `M3` 기준은 **`s0`** 고정 (`Oracle`은 `alarm_score.py`와 동일하게 `PAST`만 `obs_mask`).
   - 데스크톱에 `어려운음성목록.csv` 생성 스크립트가 없으면 `labels` + `crossing` `>= 0.99`를 하드 게이트로 두고, `mf_val` 공식 채점은 원본 `어려운음성목록.csv` 그대로 사용.
   - Isotonic 대신 **`a > 0` 엄격 단조 Platt 스케일링**을 `webapp_export.py` 표시 계층에만 적용(`val_*_prob.parquet`는 원확률 유지), 웹앱 기본 채점은 `Op-HighRecall` + `Op-Balanced` 확정 배지 병기.
5. **원격 데스크톱 프리플라이트**: `100.75.146.106`이 온라인이 되면 `sehyun_1130/어려운음성목록.csv` 생성 규칙과 기존 PBL 경고 CSV 경로를 1회 확인해 Track 1·3에 반영 `[원격 미확인]`.
6. **실행 시 모델 분업**: 본 설계서 승인 → 구현 계획서 개정 직후, 실제 병렬 구현 단계에서 `/swarm`으로 Neon(코디네이터) + Hydrogen 4워커 체제로 진입할지 여부.
