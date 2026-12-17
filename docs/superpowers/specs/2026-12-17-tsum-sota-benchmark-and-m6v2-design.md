# T-SUM 오픈소스 AV2 SOTA(`SIMPL`) 정량 비교 및 지도 없는 `M6-v2` 고도화 설계서

- 작성일: 2026-12-17
- 대상 저장소: `26-2_TSUM` (단독 범위; `26-2_PBL` R4/E4 범위 제외, `pbl` 폴더는 기존 자산만 읽기 전용 참고)
- 작업자: 김태형 (Track 3 / 저장소 오너)
- 일정 맥락:
  - **1단계(안 1, 본 설계 범위)**: `2026-12-17 ~ 12-18` (금요일) 완료 목표 — 10주차 보고서 및 결과 보고서 작성용 정량 근거 확보
  - **2단계(안 2, 주말 선택 확장)**: `2026-12-19 ~ 12-20` (금요일 이후 추가 작업 가능 여부 확인 후, 본 설계의 산출물·인터페이스를 100% 재사용해 확장)
  - **최종 본선 발표**: `2026-12-22`
- 기준 선행 산출물: `origin/main` `8539d0e` (`M1`~`M6` + `Oracle` v1 `mf_val` 단일 동결 완료, `45 passed`)

---

## 1. 의도와 추진 배경 (Why)

### 1-1. 발표 설득력 관점의 두 가지 핵심 공백
1. **외부 오픈소스 SOTA 대비 당위성 공백**:
   - 현재 `26-2_TSUM`은 내부 기준선(`M1` 규칙, `M2` CV, `M3` PBL `E2`+규칙, `M4` 곡률 규칙, `M5` 과거 LightGBM, `Oracle`)에 대해서만 평가되어 있다.
   - 발표 심사에서 *"같은 Argoverse 2로 학습된 공개 궤적 SOTA 모델과 비교했을 때 지도 없는 자체 경량 모델이 실제로 어떤 장점이 있는가?"*라는 질문에 실측 수치로 답해야 한 학기 연구의 설득력이 완성된다.
2. **현재 `M6 (v1)`의 세 가지 실측 약점**:
   - **정차/주차 차량 오경보 ("서 있는 차")**: 기존 `26-2_PBL` 규칙(`M1`~`M3`)은 절대 속도를 보지 않아 커브에서 길가 정차 차량을 대량 오탐했다. `M5`/`M6`가 이를 학습으로 크게 줄였으나, 현재 `PAST_FEATURE_COLS`(26열)에 **상대차 세계좌표 절대속력(`v_abs`)과 정차 판별 피처가 명시적으로 빠져 있다.**
   - **곡선 구간 성능 및 `M5` 대비 역전**: `mf_val` 동결 결과(`results/tables/model_straight_curve.md`)에서 `M6 (v1)`의 곡선 재현율은 **53.57%** (직선 87.16%)에 머물며, 곡선 `PR-AUC_env`는 `M6` **0.0917** < `M5` **0.1039**로 과거 전용 LightGBM에 미세하게 밀린다.
   - **`M5` vs `M6` 전체 격차 보강**: 전체 `PR-AUC_env`가 `M5` `0.3941` → `M6` `0.4056` (`+0.0115`)으로 우세하지만, "왜 `E2` 딥러닝 백본을 결합했는가"를 더 단단히 입증하려면 곡선·정차차 약점을 해소해 `M6-v2`의 우위를 넓혀야 한다.

### 1-2. 우리가 SOTA 대비 실제로 이길 수 있는 과학적 가설
1. **경보 성능 자체의 우위 (`SIMPL + 규칙` vs 지도 없는 `M6`/`M6-v2`)**:
   - `SIMPL`은 궤적 예측기이므로 기존 경고 규칙(`sehyun_1130/rules.py`)에 넣으면 우리가 이미 확인한 `Oracle`(정답 미래 궤적 + 규칙)의 물리적 상한(정밀도 **12.97%**, 곡선 정밀도 **2.35%**)에 묶인다. 따라서 지도 없는 분류기 `M6`/`M6-v2`가 **HD Map을 다 쓰는 SOTA+규칙보다 끼어들기 경보 정밀도·F1·오경보 억제에서 실제로 앞설 것**으로 기대된다.
2. **블랙박스(지도 없음) 조건에서의 SOTA 붕괴 vs 우리 모델의 강건성**:
   - `SIMPL`의 차선 토큰을 제거한 **`SIMPL (No-Map)`** 조건에서 궤적·경보 성능 저하를 직접 측정하면, HD Map 의존 SOTA를 일반 블랙박스에 그대로 적용하기 어렵다는 근거가 수치로 확정된다.
3. **운용 조건 우위**: `SIMPL`은 5초 관측(`tc=49`)과 HD Map을 요구하는 반면, 우리 모델은 **HD Map 0%, 과거 2초(`tc ≥ 19`)**로 조기 경보(`t_cross < 50` 포함)가 가능하다.

---

## 2. 목표, 비목표, 반목표 (Goals / Non-Goals / Anti-Goals)

### 2-1. 목표 (Goals)
1. **오픈소스 AV2 SOTA (`SIMPL`) 공식 체크포인트 실측 벤치마크 (`mf_val` 24,988장면, `tc=49`)**:
   - 공식 사전학습 가중치(`HKUST-Aerial-Robotics/SIMPL`, `saved_models/simpl_av2_bezier_ckpt-fix.tar`)를 격리 환경(`~/venvs/simpl`)에서 실행한다.
   - **`SIMPL (HD Map ON)`**과 **`SIMPL (No-Map, 차선 토큰 0개)`** 두 조건 모두 추론한다.
   - ① **3초 궤적 정확도 (`ADE@1s/2s/3s`, `FDE@1s/2s/3s`, 직선·곡선 분해)**를 `SIMPL Top-1 (K=1)`, `SIMPL min_6 (K=6)`, `SIMPL No-Map Top-1 / min_6`, `E2 (2s, No-Map, K=1)`, `CV`와 동일 대상 차량 집합에서 비교한다.
   - ② **`tc=49` 동일 시점 끼어들기 경보 성능**을 `SIMPL (HD Map) Top-1+규칙`, `SIMPL (No-Map) Top-1+규칙`, `SIMPL (HD Map) K=6 확률합`, `SIMPL (No-Map) K=6 확률합`, `M3`, `M5`, `M6 (v1)`, `M6-v2`, `Oracle`로 비교한다.
   - ③ **시스템 비교표**(파라미터 수, 지도 필요 여부, 최소 관측 길이, 장면당 추론 지연 ms, 조기경보 가능 범위 `t_cross`)를 산출한다.
2. **지도 없는 `M6-v2` 고도화 (동결 `E2` 재사용, 100% 엄격 인과 · 무누수)**:
   - 원본 캐시(`rel_xy.npy`, `ego_pose.npy`, `valid.npy`, `agent_meta.npy`)에서 **17개 신규 지도 없는 인과 피처**(상대차 세계좌표 절대속력·정차 판별 6종, 주변차 집단 흐름 `neighbor_flow` 8종, 다중 스케일 곡률 3종)를 추출해 기존 26열과 합친 43열 `past_features_v2`를 구축한다.
   - `train-fit` 학습 · `train-dev` 단독 검증으로 **`M5-v2`**, **`M6-B-v2`**, **인과 시간 스무딩(EMA) 및 곡선 학습 가중치**를 탐색·잠금(`dev_selection_lock_v2.json`)한다.
   - `train-dev` 사전 승격 게이트를 통과한 최종 후보를 **`mf_val` 단일 동결 평가**해 기존 `M1`~`M6 (v1)`과 나란히 보고한다.
3. **2단계(안 2, 주말 확장) 무손실 연결 인터페이스 확보**:
   - `SIMPL` 어댑터는 평가 시점 인자(`eval_timesteps`, 기본 `[49]`)를 받도록 설계해 주말에 `range(49, 110)` 슬라이딩으로 코드 재작성 없이 확장한다.
   - `features_past_v2_{fit,dev,val}.parquet`(43열)를 독립 산출물로 보존해 주말에 `M6-A-v2` MLP 재학습 및 추가 GBDT 스태킹 입력으로 즉시 재사용한다.

### 2-2. 비목표 (Non-Goals)
- 발표 PPTX 슬라이드, 10주차 보고서, 최종 결과 보고서 문서 작성 자체(본 작업은 해당 문서에 들어갈 확정 수치·표·차트·브리핑 갱신까지만 수행).
- `E2` 3시드 궤적 백본 재학습, `M6-A` 192d MLP 재학습(안 2 주말 범위), `SIMPL` 파인튜닝 또는 `tc=49..109` 전 구간 슬라이딩 실행(안 2 주말 범위).
- `Forecast-MAE`, `DeMo`, `QCNet` 등 구버전 CUDA C++ 확장 의존 모델 포팅.
- `26-2_PBL` 범위(IPM 복원 평가 `R4`, 노이즈 학습 `E4`), `pbl` 폴더 코드 수정 또는 외부 미공유 코드 대기.

### 2-3. 반목표 (Anti-Goals — 기술적으로 동작해도 실패로 간주)
1. **데이터 누수 / `mf_val` 반복 튜닝**: `M6-v2`의 피처 선택, 곡선 가중치, EMA 알파, 임계값, Platt 계수를 `mf_val` 결과를 보고 조정하는 행위 절대 금지(오직 `train-fit`/`train-dev`에서만 확정).
2. **불공정 SOTA 왜곡 비교**: `SIMPL`을 원래 학습되지 않은 비정상 입력으로 왜곡하거나 `K=6` 확률 정보를 무시하고 단면만 깎아내리는 비교 금지(원래 `tc=49` 분포 + `K=1`·`K=6` 병기 + `HD Map ON/OFF` 병기로 정직 비교).
3. **기존 `v1` 동결 자산 훼손**: 이미 검증·커밋된 `M1`~`M6 (v1)` 동결 수치(`val_freeze_summary.json`, `dev_selection_lock.json`)를 덮어쓰거나 삭제하지 않는다.
4. **읽기 전용 자산 오염 또는 대용량 파일 커밋**: `~/26-2_PBL`, `~/pbl_data`, `~/venvs/bevtraj`, `~/venvs/tsum`, `/Users/taehyeong/Documents/GitHub/pbl` 변경 금지; `.tar`, `.ckpt`, `.npy`, `.parquet`, `bundle.json` Git 커밋 금지.

---

## 3. 제약 조건 (Constraints)

1. **원격 GPU 데스크톱 의존성**: `DESKTOP-OOGAA4B` (`tsum-desktop`, `100.67.92.39`, WSL `Ubuntu-26.04`, RTX 5060 8 GiB, 47 GiB RAM, Python 3.14.4 + PyTorch 2.15)는 2026-12-17 현재 오프라인/절전 상태다. 로컬 Mac에서 코드·단위테스트·Mock E2E 검증을 먼저 완료하고, 데스크톱이 켜지는 즉시 원격 실행을 수행한다.
2. **가상환경 완전 격리**:
   - `SIMPL` 실행은 신규 가상환경 **`~/venvs/simpl`**과 데이터 캐시 **`~/tsum_data/sota/simpl/`**에서만 수행한다(`~/venvs/tsum`과 `~/venvs/bevtraj`에 `av2`/`shapely` 충돌 패키지 추가 금지).
   - Python 3.14 호환성 패치: `SIMPL` 원본 `simpl/simpl.py`의 `from fractions import gcd`를 `from math import gcd`로 패치한다(클론된 `~/tsum_data/sota/simpl/repo/` 내에서만 패치).
3. **웹 조사 도구 규약**: 추가 외부 자료 확인이 필요할 경우 Aside MCP `repl`만 사용한다(`search_web`, Aside `exec`, Aside 에이전트 위임 금지).
4. **거버넌스 및 라이선스**:
   - 모든 신규 산출물(표·차트·문서)에 `Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0` 귀속 문구를 포함한다.
   - `AGENTS.md`·`CLAUDE.md`(바이트 동일 유지)·`src/tsum/schema.py`·`scripts/check_ownership.py`를 오너(Track 3) 권한으로 갱신해 신규 경로와 `.tar` 차단 규칙을 등록하고, 커밋 전 `python scripts/check_ownership.py --member 김태형 --owner-integration` 및 `pytest tests/ -v` 전수 통과를 확인한다.

---

## 4. 검토한 대안과 선택 근거 (Approaches)

> 사전 탈락: `Forecast-MAE`/`DeMo`/`QCNet`은 구버전 PyTorch/CUDA C++ 확장(`natten`, `mamba`, `torch-scatter`)이 RTX 5060(`sm_120`, Python 3.14)과 호환되지 않아 제외. `E2` 3시드 백본 재학습은 일정 리스크로 제외.

| 대안 | 핵심 구성 | 장점 | 트레이드오프 |
|---|---|---|---|
| **안 1 (사용자 확정)** | `SIMPL` 표준 `tc=49` 24,988장면(HD-Map ON/OFF, `K=1`·`K=6`) + 원본 캐시 기반 `M6-v2` 신규 17피처(`v_abs`, `neighbor_flow`, 다중 곡률) + EMA 스무딩 | `SIMPL` 원래 학습 분포(`tc=49`) 준수로 반론 차단; RTX 5060 ~1.5~2.5시간 내 완료(금요일 보고서 일정 준수); 정차·곡선 핵심 신호 확보; 주말 안 2로 100% 확장 가능 | `SIMPL` 경보 비교가 `tc=49` 시점 슬라이스로 한정됨 |
| 안 2 (주말 확장 예정) | `SIMPL` 전 구간 `tc=49..109` 슬라이딩 추론 + `M6-A` MLP 재학습 + 추가 GBDT 스태킹 | `main` 176건 대부분(`t_cross ≥ 50`)에 대해 사건 단위 1:1 대결 가능, `M6-v2` 상한 극대화 | 150만 씬-스텝 전처리·추론 + MLP 재학습에 반나절~하루 소요, 금요일 보고서 마감 압박 |
| 안 3 | `SIMPL` `tc=49` 1회 + 기존 `features_*.parquet` 열 조합만으로 `M6-B` 튜닝(30분) | 최단 실행 시간, 기존 산출물 무변경 | `neighbor_flow`·정확한 2D `v_abs` 부재로 곡선/정차 개선 폭 제한 |

- **선택**: **안 1을 1차 확정**하고(금요일 10주차/결과 보고서 반영), 모든 모듈과 데이터 계약을 **주말 안 2 확장 시 재사용 가능**하게 설계한다 `[사용자 결정]`.

---

## 5. 상세 기술 설계 (How)

### 5-1. Part A — 오픈소스 AV2 SOTA (`SIMPL`) 비교 파이프라인

#### 1) 모델 · 체크포인트 · 격리 설치
- 출처: `https://github.com/HKUST-Aerial-Robotics/SIMPL` (`main` 브랜치, MIT/학술 공개, IEEE RA-L 2024).
- 공식 AV2 사전학습 가중치: `saved_models/simpl_av2_bezier_ckpt-fix.tar` (32 MB, `scripts/simpl_av2_eval.sh` 공식 지정 가중치; `config/simpl_av2_cfg.py` 7차 Bezier, `in_actor=14`, `in_lane=16`, `d_embed=128`, `n_scene_layer=4`, `K=6`, `obs_len=50`, `pred_len=60`).
- 격리 위치:
  - 코드 클론: `~/tsum_data/sota/simpl/repo/` (단 1줄 호환 패치: `simpl/simpl.py`의 `from fractions import gcd` → `from math import gcd`).
  - 가상환경: `~/venvs/simpl` (`torch`는 기존 PyTorch 2.15 CUDA 휠 공유/설치 + `av2`, `shapely`, `pandas`, `pyarrow`, `scipy`, `tqdm`).
  - **로컬 Mac 단위테스트**: `SIMPL` 외부 체크포인트나 `av2` 없이도 합성 텐서·더미 가중치로 좌표 역변환, `No-Map` 0-차선 마스킹, 궤적 ADE/FDE, `tc=49` 경보 비교표 생성을 `pytest tests/test_simpl_benchmark.py`로 100% 검증한다.

#### 2) 전처리 · 대상 차량 커버리지 · `No-Map` 절제 정의
- 원본 입력: `~/pbl_data/av2/mf/val/<seq_id>/{scenario_<seq_id>.parquet, log_map_archive_<seq_id>.json}` (읽기 전용).
- **원본 `av2_preprocess.py`의 대상 차량 탈락 방지 보강 `[설계자 결정]`**:
  - 원본 `SIMPL` 전처리(`data_av2/av2_preprocess.py:147`)는 `min_dist_to_map > 20 m`인 `unscore` 트랙을 버린다.
  - 우리 어댑터(`src/tsum/sota/simpl_adapter.py`)는 `mf_val`의 `alarm_val` 전체 평가 집합(`object_type in {vehicle, bus}`, `object_category != 0`, `bev_obs_mask` 내 `tc` 유효, 최근 20스텝 내 `obs_valid ≥ 10`)에 속하는 모든 차량이 누락되지 않도록 해당 트랙을 항상 액터 목록에 포함시킨다(`AV`는 항상 포함, `focal`은 슬롯 0 유지).
- **`SIMPL (HD Map ON)`**: AV2 정적 지도(`ArgoverseStaticMap`)에서 원본 `get_lane_graph`와 동일하게 16차원 차선 노드 피처·`lane_ctrs`·`lane_vecs`·상대위치인코딩(`RPE`)을 구성해 추론한다.
- **`SIMPL (No-Map)` (지도 없는 블랙박스 조건 절제)**:
  - **완전 0-차선 토큰 제거**: `lanes`를 `(0, 9, 16)`, `lane_idcs`를 빈 인덱스 텐서로 전달하고, `FusionNet`에서 `lanes.shape[0] == 0`일 때 `lane_net`/`proj_lane` 호출을 건너뛰어 `tokens = _actors`와 액터-액터 `RPE`만으로 `SymmetricFusionTransformer`를 실행한다(가짜 더미 차선 없이 순수 지도 제거; `AV2Dataset`의 `scene_ctrs = trajs_ctrs` 단독 구성).
- **2단계(안 2) 슬라이딩 확장 인터페이스**:
  - 어댑터 핵심 함수 `run_simpl_inference(av2_val_dir, cache_val_dir, ckpt_path, out_dir, *, eval_timesteps=(49,), map_mode="both", batch_size=32, device="cuda")`로 시그니처를 고정한다.
  - `tc != 49`일 때는 `[tc - 49 .. tc]` 50스텝을 관측 창으로 슬라이스해 동일한 `SIMPL` 입력 텐서로 조립한다(1단계에서는 `eval_timesteps=(49,)`만 실행).

#### 3) 좌표계 역변환 및 3초 정렬 계약 (누수·왜곡 차단)
- `SIMPL` 출력 `res_reg[b]` (`[N_actors, K=6, 60, 2]`)은 **각 액터 자신의 `tc` 시점 로컬 좌표**다.
- 정확한 역변환(원본 `av2_preprocess.py:375-393`의 역연산):
  1. `p_scene(i, k, t) = p_act(i, k, t) @ R_act(i)^T + orig_act(i)` (`R_act = [[vx, -vy], [vy, vx]]`, `(vx, vy) = trajs_vecs[i]`)
  2. `p_city(i, k, t) = p_scene(i, k, t) @ R_seq^T + orig_seq`
  3. 3초 정렬: `SIMPL`의 60스텝(`0.1s..6.0s`) 중 앞 **30스텝(`t = tc+1 .. tc+30`, `0.1s..3.0s`)**만 취해 `E2`(30스텝)와 정확히 시간 축을 맞춘다.
- **좌표계 통일 및 공정 비교 규칙 (세 평가 축 분리) `[설계자 결정]`**:
  - **축 1 — 3초 궤적 정확도 (`ADE@1s/2s/3s`, `FDE@1s/2s/3s`, `MissRate@2m`)**:
    - 평가 대상 집합: `mf_val` 전체 24,988장면 중 `tc=49`에서 `alarm_val` 조건(`0 ≤ x ≤ 50, |y| ≤ 15`, non-fragment `vehicle`/`bus`, `obs_valid ≥ 10`)을 만족하고 미래 `t = 50..79` 중 유효 정답이 존재하는 차량 전체 — **주 표는 ROI (`0 ≤ x ≤ 35, |y| ≤ 8`)와 전체 BEV (`0 ≤ x ≤ 50, |y| ≤ 15`)를 모두 병기**하고, 각각 직선 vs 곡선 분해를 포함한다.
    - `E2` 예측 `rel_xy_pred(t)`를 GT `ego_pose[t]`로 city 좌표로 변환하거나, 동치로 `SIMPL`의 `p_city(t)`를 GT `ego_pose[t]`로 ego 상대좌표로 변환해 비교한다(강체 등거리 변환이므로 유클리드 오차는 완전히 동일).
    - **단일 모델 공정 비교 vs 앙상블 분리**: `E2 (2s, No-Map, K=1)`는 단일 체크포인트 `SIMPL`과 공정 1:1 비교를 위해 **단일 시드 평균 ± 표준편차(`s0, s1, s2`)**를 주 비교 행으로 보고하고, **3시드 평균 궤적(`E2 3-seed mean`)**은 별도 참고 행으로 병기한다. `SIMPL`은 **`Top-1 (최고 확률 모드, K=1)`**과 **`min_6 (K=6 중 최소 오차 모드)`**를 모두 보고한다.
  - **축 2 — `tc=49` 시점 끼어들기 경보 비교 (100% 인과적 자차 프레임 · `val_freeze` 동일 모수)**:
    - **공통 평가 모수**: `val_freeze`와 완전히 동일하게 `mf_val` `alarm_val`의 **`tc=49` 전체 행 집합(`0 ≤ x ≤ 50, |y| ≤ 15`, `obs_valid ≥ 10`, non-fragment `vehicle`/`bus`, `main` 제외 목록 적용)**을 공통 모수로 사용한다. `M5`/`M6`/`M6-v2`는 기존과 동일하게 ROI 밖을 `0`으로 채우며, ROI 게이트의 유불리를 완전 분리하기 위해 `SIMPL` 역시 **비게이트(`SIMPL+규칙`, `M3`와 1:1)**와 **ROI 게이트(`SIMPL+규칙+ROI`, `M3+ROI`·`M5`·`M6`·`M6-v2`와 1:1)**를 모두 보고한다.
    - 미래 GT `ego_pose[50..79]`를 절대 쓰지 않는다. `SIMPL`은 대칭 다중 에이전트 모델이므로 **`AV`(자차) 자신의 미래 3초 궤적 `p_city_AV_pred(t)`**(Top-1 모드)도 함께 예측한다. 자차 미래 헤딩은 `p_city_AV_pred`의 연속 변위 접선(속력 `< 0.5 m/s`일 때는 `tc=49` 자차 헤딩 유지)으로 계산해 **인과적 예측 자차 프레임 `ego_pred(t)`**을 구성하고, 여기에 각 대상 차량의 `SIMPL` 예측 모드 `k ∈ {0..5}`를 투영해 `fut_xy_simpl(k, t)`를 얻는다.
    - *(진단용 보조 행)* 미래 GT 자차 프레임에 투영한 `SIMPL (GT-Ego Ref) + 규칙`도 참고 행으로 1줄 추가해, `SIMPL` 경보 오차 중 "자차 예측 오차"와 "규칙 자체 한계"를 분리한다.
    - **경보 산출 2종**:
      1. **`SIMPL Top-1 + 규칙` (및 `+ROI`)**: 최고 확률 모드(`argmax(prob)`)를 `sehyun_1130/rules.py:alarm_from_prediction(past_20, fut_30)`에 입력 → `M3` / `M3+ROI`와 완전 동일 규칙으로 1:1 비교.
      2. **`SIMPL K=6 확률합 (Prob-Weighted Rule)` (및 `+ROI`)**: `p_simpl = sum_{k=0..5} prob_k * alarm_from_prediction(past_20, fut_30_k) ∈ [0, 1]` → `SIMPL`의 다중모드 확률을 전부 활용해 `tc=49` 슬라이스에서 `M5`/`M6`/`M6-v2`와 **윈도우 PR-AUC, ROC-AUC, 동일 재현율에서의 FP 수, 동일 FP 예산에서의 재현율**을 직접 비교!
    - **`tc=49` 슬라이스 정답 정의**: `sehyun_1130/labels_v0.3.1.csv`(`main` 제외 목록 적용, `t_cross ∈ [49, 74]`인 끼어들기 창이 양성 `y=1`; `t_cross ∈ [49, 74]`에 해당하는 어려운 음성 창을 별도 집계). 모든 모델(`M1`, `M2`, `M3`, `M3+ROI`, `M5`, `M6 (v1)`, `M5-v2`, `M6-v2`, `Oracle`, `SIMPL HD-Map`, `SIMPL No-Map`)을 정확히 같은 `tc=49` 행 모수에서 채점한다.
  - **축 3 — 시스템·배포 비교표 (실제 배포 구성 투명 계상)**:
    - 단일 모델과 실제 배포 앙상블의 파라미터·지연을 혼동하지 않도록 5개 행으로 분리 보고한다: ① `SIMPL (HD-Map, 1 ckpt)`, ② `SIMPL (No-Map, 1 ckpt)`, ③ `E2 (1-seed, No-Map, 1.83M)`, ④ `M5-v2 (Past-Only LGBM, CPU-only, 0 NN params)`, ⑤ `M6-v2 (실제 배포 앙상블: 3×E2 5.50M + 9×M6-A MLP + 3×LGBM)`.
    - 추론 지연은 **GPU 순수 forward (`ms/scene`, batch 1 / batch 32)**과 **End-to-End (`CPU 전처리 + GPU forward`, `SIMPL`의 `ArgoverseStaticMap`/`shapely` 차선 그래프 구축 포함 vs `M5-v2`/`M6-v2` 피처+추론)** 두 열을 모두 실측한다.
    - 그 외 HD Map 필요 여부, 최소 관측 길이(`2.0s` vs `5.0s`), `mf_val` 전체 176건 중 관측 길이 제약으로 대응 가능한 사건 비율(`t_cross ≥ 19` 100% vs `t_cross ≥ 50` 커버리지)을 함께 보고한다.

---

### 5-2. Part B — 지도 없는 `M6-v2` 고도화 파이프라인

#### 1) 신규 17개 지도 없는 엄격 인과 피처 (`PAST_V2_EXTRA_COLS`, 총 `26 + 17 = 43`열)
모든 피처는 시점 `tc`에서 **오직 과거 창 `[max(0, tc-19) .. tc]`**의 `rel_xy`, `valid`, `ego_pose`, `agent_meta`만 참조하며 HD Map을 전혀 사용하지 않는다. (`src/tsum/features/past_features_v2.py` 신규 모듈로 분리해 기존 `past_features.py` v1 호환성을 100% 유지한다.)

- **그룹 1 — 상대차 세계좌표 절대속력 · 정차 판별 · 상대 진행각 (6열, "서 있는 차" 오경보 차단)**:
  - 과거 유효 프레임 `t ∈ [tc-19..tc]`에 대해 `ego_pose[t]=(ex, ey, h)`로 세계좌표 `(wx(t), wy(t))`를 인과 복원:
    1. `v_abs_05`: 최근 0.5초 세계좌표 평균 속력(m/s, 경로 거리 / dt; 유효 <2이면 0).
    2. `v_abs_10`: 최근 1.0초 세계좌표 평균 속력(m/s).
    3. `v_abs_20`: 최근 2.0초 세계좌표 평균 속력(m/s).
    4. `net_disp_world_10`: 최근 1.0초 세계좌표 시작-끝 순변위 `hypot(wx_end-wx_start, wy_end-wy_start)`(m) — 정차 노이즈·바운딩 떨림과 실제 이동 분리.
    5. `v_ratio_ego`: `v_abs_10 / max(v_ego, 1.0)` (상한 `5.0` 클립) — 정차/서행 차량 vs 추월/유사속도 끼어들기 분리.
    6. `heading_toward_ego_sin`: 최근 1.0초 세계좌표 속도 벡터 `(vx_w, vy_w)`가 속력 `≥ 1.0 m/s`일 때 자차 헤딩 `h(tc)` 대비 상대 진행각 `d_psi = wrap(atan2(vy_w, vx_w) - h(tc))`를 구하고, 대상 차량이 자차 좌측(`y_tc > 0`)이면 `-sin(d_psi)`, 우측(`y_tc < 0`)이면 `+sin(d_psi)`로 부호 정렬한 값(자차 차로 쪽으로 기수가 꺾여 들어올수록 `+`, 멀어지면 `-`, 정차 차량은 `0.0`).
- **그룹 2 — 지도 없는 주변차 집단 흐름 `neighbor_flow` (8열, 곡선 도로 흐름 vs 단독 끼어들기 분리)**:
  - 시점 `tc`에서 **자기 자신(`slot`)을 제외한** 동일 장면의 유효 주행 차량(`agent_meta[:, 0] in {0, 4}`, `agent_meta[:, 1] != 0`, `bev_obs_mask` 내 `tc` 유효, 최근 1.0초 세계속력 `v_abs_10 ≥ 1.5 m/s`인 이동 이웃 차량 집합 `N_mov`)으로부터 계산 (`N_mov`가 비어 있으면 모든 흐름 중앙값 `0.0`, 편차는 대상 자체 값으로 안전 폴백):
    7. `nbr_count_moving`: `|N_mov|` (이동 중인 주변 차량 수).
    8. `nbr_same_side_count`: `N_mov` 중 대상 차량과 같은 측면(`sign(y_tc)`)에 있는 차량 수.
    9. `nbr_med_vy_10`: `N_mov`의 부호 있는 1.0초 원시 횡속도 `d(y)/dt` 중앙값(m/s) — 자차가 아직 진입하기 전 전방 도로의 굽힘 흐름 포착.
    10. `nbr_med_vy_curv_10`: `N_mov`의 부호 있는 1.0초 곡률보정 횡속도 `d(y_curv)/dt` 중앙값(m/s) — 단일 원호 `kappa`의 잔여 곡률 오차 보정.
    11. `target_vs_nbr_vy_app_10`: 대상 차량의 부호 정렬 횡접근속도에서 주변차 집단 흐름을 뺀 순접근속도 `sign_y * (nbr_med_vy_10 - vy_target_10)` (m/s; 도로와 함께 휘는 차는 `≈ 0`, 혼자 끼어드는 차는 큰 `+`).
    12. `target_vs_nbr_vy_curv_app_10`: `y_curv` 공간에서의 동일 순접근속도.
    13. `nbr_med_rel_heading`: `N_mov`의 자차 헤딩 대비 상대 진행각 `d_psi` 원형 중앙값(rad, `[-pi, pi]`) — 지도 없는 전방 차로 접선 각도 추정.
    14. `target_vs_nbr_heading_inward`: 대상 차량의 `d_psi - nbr_med_rel_heading`를 자차 차로 진입 방향(`-sign(y_tc)`)으로 부호 정렬한 값(rad; 주변 흐름 대비 단독으로 자차 차로 쪽으로 꺾은 조향각).
- **그룹 3 — 다중 스케일 인과 자차 곡률 (3열, 곡선 진입·이탈 지연 완화)**:
  - `estimate_ego_kinematics_shard`를 `window_steps=5`(0.5초) 및 `window_steps=20`(2.0초)로 추가 실행(엄격 인과 `ego_pose[:tc+1]`):
    15. `kappa_ego_05`: 최근 0.5초 곡률(곡선 진입·이탈 즉각 반응).
    16. `kappa_ego_20`: 최근 2.0초 곡률(안정적 정상 곡선 추정).
    17. `dkappa_scale_diff`: `kappa_ego_05 - kappa_ego_20` (곡선 진입/이탈 전환 지표; 절댓값이 클수록 단일 원호 가정 불확실성 증가).

#### 2) 모델 학습 · 시간 스무딩 · `train-dev` 단독 잠금 전략 (Zero Leakage)
- **후보군 (전부 `train-fit`에서만 학습, `train-dev`에서만 비교·선정)**:
  1. **`M5-v2`**: `PAST_FEATURE_COLS + PAST_V2_EXTRA_COLS` (43열) LightGBM (3시드 앙상블 평균 확률, `seed ∈ {0, 1, 2}`).
  2. **`M6-B-v2`**: `43열 + E2_FEATURE_COLS(16열) + m6a_prob(기존 동결 OOF)` = **60열** LightGBM (3시드 앙상블 평균 확률).
  3. **`M6-B-v2 (no OOF)`**: 절제 비교용 (`m6a_prob` 제외 59열).
- **체계적 소규모 `train-dev` 선택 그리드 (모델별 독립 공정 탐색) `[설계자 결정]`**:
  - `M5-v2`, `M6-B-v2`, `M6-B-v2 (no OOF)` **세 모델 각각에 동일한 12개 조합 그리드(`2 × 학습체계 × 2 × num_leaves × 3 × ema_alpha`)를 독립 적용**해 각 모델이 자기 최적 설정으로 공정 경쟁하도록 한다(`ema_alpha`는 학습 후 확률 후처리이므로 모델당 실제 GBDT 학습은 4조합 × 3시드 = 12회, 전체 CPU 수십 분 이내).
  - 탐색 축 3가지:
    1. **샘플링 · 곡선/정차 가중치 체계 (2안 비교)**:
       - 일반 음수 행은 `(seq_id, is_curve, is_stationary)` 층화로 추출해 정차 차량(`v_abs_10 < 0.5 m/s`)과 곡선 구간(`|kappa_ego| ≥ 0.002` 또는 `|kappa_ego_20| ≥ 0.002`) 음수가 고르게 포함되도록 보장한다.
       - **Regime A (균등 기본)**: `neg_ratio=20`, 전 행 `sample_weight=1.0` (순수 17개 신규 피처 효과 검증).
       - **Regime B (곡선·정차 강화)**: `neg_ratio=30`, 곡선 양성·곡선 어려운 음성 `sample_weight=2.0` + **곡선 일반 음수 및 정차 음수(`v_abs_10 < 0.5 m/s`, `y=0`) `sample_weight=1.5`** (곡선 재현율 상향과 곡선·정차 오경보 억제를 동시에 학습; `train-dev` 평가 지표는 원본 비가중 그대로).
    2. **LightGBM 정규화 + 조기 종료**: `train-fit` 내부 20% 시나리오 검증 분할(`seq_id` 기준)으로 `early_stopping(50)` + `n_estimators=1000`, `num_leaves ∈ {31, 63}`, `min_child_samples=50` 적용, 3시드 평균으로 분산 축소.
    3. **엄격 인과 시간 EMA 스무딩 (`src/tsum/eval/temporal_smooth.py`)**:
       - 트랙별 시간순 정렬 후, 연속 프레임(`t - t_prev == 1`)이면 `p_ema[t] = alpha * p[t] + (1 - alpha) * p_ema[t-1]`, 갭(`t - t_prev > 1`)이면 `p_ema[t] = p[t]`로 리셋.
       - **하드 리드타임 하한 게이트**: 후보 `alpha ∈ {1.0 (스무딩 없음), 0.6, 0.4}` 중 **`train-dev` `Op-HighRecall` 평균 리드타임(`lead_mean`) `≥ 1.35 s`** (`M3` 기준선 유지)를 만족하는 후보만 적격 처리한다(전부 미달 시 `alpha=1.0` 폴백). 적격 후보 중 `train-dev PR-AUC_env` 최대(`1e-4` 이내 동률 시 곡선 `PR-AUC_env` → `lead_mean` 순)인 단일 `alpha`를 잠근다.
- **잠금 파일 (`eval/dev_selection_lock_v2.json`)**:
  - 기존 `dev_selection_lock.json`을 덮어쓰지 않고 별도 `dev_selection_lock_v2.json`에 모델별(`m5_v2`, `m6b_v2`, `m6b_v2_no_oof`) 선정 `{regime, num_leaves, ema_alpha, dev_pr_auc_env, dev_curve_pr_auc_env, dev_lead_mean, thresholds, platt_calibrators}`와 최상위 `promotion_passed: bool`을 잠근다.
- **`train-dev` 사전 승격 게이트 & `mf_val` 단일 동결 평가 및 하위 산출물 계약 `[설계자 결정]`**:
  - `dev_selection_lock_v2.json` 잠금 완료 후 **`mf_val`을 정확히 1회 평가**(`eval/val_freeze_v2_summary.json`)한다.
  - **결과 표기**: `results/tables/model_comparison.{csv,md}`, `model_straight_curve.{csv,md}`, `model_ablation.{csv,md}`에는 기존 동결 `M1`~`M6 (v1)` 수치를 그대로 보존한 채 `M5-v2`, `M6-v2 @ Op-HighRecall`, `M6-v2 @ Op-Balanced`, `M6-B-v2 (no OOF)` 행을 병기한다(전·후 개선 효과 투명 비교).
  - **승격 조건 및 웹앱·오류사례 갱신 계약**: `train-dev`에서 `M6-v2`의 `PR-AUC_env`가 `M6 (v1)` (`0.4277`)을 초과하고 `M5-v2` 이상이면 `promotion_passed=True`로 승격한다.
    - 승격 시 `webapp/bundle.json`은 기존 4모델 UI·색상 팔레트를 깨지 않도록 **`M1`, `M3`, `M5-v2`, `M6-v2` 4모델 구성**으로 재추출(`meta.model_version = "v2"`, 브리핑 시연 스크립트 일치)하고, 기존 v1 오류 산출물(`error_taxonomy.csv`, `results/figures/cases/`)은 훼손하지 않은 채 **`results/tables/error_taxonomy_v2.csv`, `error_cases_v2.csv`, `results/figures/cases_v2/*.png`**를 추가 생성해 [final-presentation-briefing.md](file:///Users/taehyeong/Documents/GitHub/26-2_TSUM/docs/final-presentation-briefing.md)를 갱신한다.
    - 승격 미달 시 기존 `M6 (v1)`과 `webapp/bundle.json`을 주력으로 유지하고 `v2` 실험 결과는 정직한 추가 비교 행으로만 기록한다.
    - **정차 차량 오경보 전용 진단 집계 (`stationary_fp_audit`)**: `mf_val`에서 `v_abs_10 < 0.5 m/s`인 정차/주차 차량 프레임·에피소드에 대해 `M1`, `M3`, `M6 (v1)`, `M6-v2` 각각의 오경보 건수를 별도 집계해 오준수님 제기 이슈("서 있는 차")가 실제로 얼마나 차단되었는지 정량 증빙한다.

---

## 6. 산출물 및 저장소 변경 범위

### 6-1. 신규 코드·테스트 (로컬 Mac 선구현·단위테스트 완료 후 데스크톱 실행)
- `src/tsum/sota/__init__.py` (동결 패키지 마커)
- `src/tsum/sota/simpl_adapter.py`: `SIMPL` 입력 전처리(ROI 무누락), `HD Map ON / No-Map` 추론 래퍼, 좌표 역변환, 3초 정렬 ADE/FDE, 인과 자차 프레임 `tc=49` 경보 비교(`Top-1+규칙`, `K=6 확률합`), 지연 벤치마크 (`eval_timesteps` 확장 가능)
- `src/tsum/features/past_features_v2.py`: 17개 신규 지도 없는 인과 피처 추출기(`v_abs`, `neighbor_flow`, 다중 곡률) + 기존 26열 병합
- `src/tsum/eval/temporal_smooth.py`: 트랙 단위 엄격 인과 EMA 스무딩
- `src/tsum/models/m6_v2.py`: `M5-v2` / `M6-B-v2` 3시드 학습, `train-dev` 그리드 선정 및 `dev_selection_lock_v2.json` 잠금, 정차 차량 오경보 감사
- `scripts/setup_simpl_env.sh`: 데스크톱 `~/venvs/simpl` 및 `~/tsum_data/sota/simpl/` 격리 설치·체크포인트 검증·`math.gcd` 1줄 패치 스크립트
- `scripts/run_simpl_benchmark.py`: `SIMPL` `mf_val` 추론·평가 CLI (GPU 유휴 확인, 체크포인트/캐시 재사용, 표·차트 생성)
- `scripts/run_m6_v2.py`: `M6-v2` 피처 추출 → `train-dev` 잠금 → `mf_val` 단일 동결 평가 → 정차차 감사 → (승격 시) 웹앱 번들 갱신 CLI
- `tests/test_simpl_benchmark.py`, `tests/test_m6_v2.py`: Mock AV2 + 합성 `SIMPL` 더미 모델 기반 좌표 역변환·`No-Map` 0-차선·인과성(미래 프레임 교란 불변)·누수 차단·정차차 판별·EMA 스무딩 단위/E2E 테스트

### 6-2. 커밋될 최종 결과 산출물 (Git 추적, 대용량 바이너리 제외)
- `results/tables/opensource_traj_comparison.{csv,md}` (`SIMPL HD-Map ON/OFF` `K=1/K=6` vs `E2` vs `CV` 3초 궤적, 직선·곡선)
- `results/tables/opensource_alarm_tc49.{csv,md}` (`tc=49` 동일 슬라이스 경보 비교: `SIMPL Top-1/K=6 HD-Map/No-Map` vs `M1/M2/M3/M5/M6/M6-v2/Oracle`)
- `results/tables/opensource_system_comparison.{csv,md}` (파라미터·지도·관측길이·지연 ms·사건 커버리지)
- `results/tables/stationary_fp_audit.{csv,md}` (정차/주차 차량 `v_abs < 0.5 m/s` 오경보 건수 비교: `M1` vs `M3` vs `M6 (v1)` vs `M6-v2`)
- `results/figures/opensource_comparison.png` (HD-Map ON vs No-Map 붕괴 & `tc=49` 경보 정밀도/오경보 비교 차트)
- 승격 시 추가 산출물(`v1` 보존): `results/tables/error_taxonomy_v2.csv`, `results/tables/error_cases_v2.csv`, `results/figures/cases_v2/*.png`
- 갱신: `results/tables/model_comparison.{csv,md}`, `results/tables/model_straight_curve.{csv,md}`, `results/tables/model_ablation.{csv,md}`, `results/figures/{pr_curves,fp_comparison}.png`, `docs/final-presentation-briefing.md` (모든 표·차트에 AV2 귀속 문구 포함)
- 거버넌스 갱신 (Track 3 오너 권한): `AGENTS.md`, `CLAUDE.md` (바이트 동일, `2026-12-21` 최종 통합 예외 기간·신규 경로 반영), `src/tsum/schema.py` (`PAST_V2_EXTRA_COLS`, `TRACK_OWNERSHIP`), `scripts/check_ownership.py` (`.tar` 금지 확장자 추가)

---

## 7. 빌더에게 위임하는 세부 결정 (Left to the Builder)

- `SIMPL` 배치 추론 시 RTX 5060 8 GiB VRAM에 맞는 최적 배치 크기(`16`/`32`/`64`) 및 멀티프로세싱 워커 수(`4`/`8`, `ulimit -n` 관리) 조정.
- `features_past_v2` 추출 시 47 GiB WSL RAM 한도 내 청크 크기 및 `float32` 메모리 매핑 구현 세부.
- `opensource_comparison.png`의 서브플롯 레이아웃, 색상 팔레트, 한글 폰트 폴백 세부(기존 `operating_point.py` 폰트 로더 재사용 권장).
- `setup_simpl_env.sh`에서 PyTorch CUDA 인덱스 URL 선택(`~/venvs/tsum`과 동일 PyTorch/CUDA 버전 자동 감지 및 재사용).

---

> Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0
