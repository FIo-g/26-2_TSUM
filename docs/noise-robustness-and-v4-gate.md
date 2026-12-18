# 과거 위치 오차가 끼어들기 경보에 미치는 영향과 v4 승격 결과

**발표 Q11 답변**

실제 블랙박스에서 같은 성능을 낼지는 아직 모릅니다. AV2에서 카메라 위치 오차를 모의해 봤습니다. 전작 IPM 오차를 기준으로 같은 차량의 위치 오차가 여러 프레임에 걸쳐 이어지면 M6-v2 예고 오경보가 689건에서 2,204건으로 늘었습니다. 매 프레임 독립적으로 흔들리면 재현율이 80.68%에서 69.32%로 떨어졌습니다.

## M6-v2 예고 경보

기존 train-dev 임계값을 고정했다(예고 0.680635, 확정 0.878450). 아래 표의 잡음 조건은 모두 **restored M6-A (not bit-identical)** 경로다. 변화량은 같은 경로로 계산한 0×와 비교했다. 마지막 행은 잡음 실험과 별도로 평가한 v4다.

| 입력 | PR-AUC_env [95% CI] | 재현율 | 정밀도 | F1 | 전체 FP [95% CI] | 곡선 FP | 정차 FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 동결 | 0.4664 [0.3782, 0.5352] | 80.68% | 20.62% | 0.3285 | 689 [622, 758] | 196 | 0 |
| 복원 · 저장 특징 | 0.4664 [0.3782, 0.5352] | 80.68% | 20.62% | 0.3285 | 689 [622, 758] | 196 | 0 |
| 복원 · 0× | 0.4664 [0.3782, 0.5352] | 80.68% | 20.62% | 0.3285 | 689 [622, 758] | 196 | 0 |
| 트랙별 상관 오차 0.5× | 0.4323 [0.3193, 0.5029] | 79.55% | 13.42% | 0.2296 | 1,607 [1,480, 1,723] | 369 | 1 |
| 트랙별 상관 오차 1× | 0.4045 [0.2871, 0.4757] | 77.84% | 11.77% | 0.2045 | 2,204 [2,051, 2,365] | 410 | 1 |
| 트랙별 상관 오차 2× | 0.3278 [0.2277, 0.3908] | 73.30% | 9.86% | 0.1738 | 2,642 [2,470, 2,814] | 461 | 1 |
| 프레임별 독립 오차 0.5× | 0.3932 [0.2860, 0.4626] | 75.00% | 15.10% | 0.2514 | 2,108 [1,936, 2,268] | 456 | 0 |
| 프레임별 독립 오차 1× | 0.3019 [0.2200, 0.3696] | 69.32% | 16.37% | 0.2649 | 1,936 [1,780, 2,089] | 401 | 0 |
| 프레임별 독립 오차 2× | 0.2342 [0.1664, 0.2993] | 55.68% | 15.23% | 0.2392 | 1,586 [1,459, 1,712] | 299 | 0 |
| v4 · 동결 입력 | 0.4679 [0.3785, 0.5370] | 80.68% | 20.62% | 0.3285 | 689 [622, 758] | 196 | 0 |

상관 오차 1×에서 오경보 변화량은 +1,515 [+1,384, +1,653]건, 재현율 변화량은 -2.84 [-7.04, +1.77]%p였다. 독립 오차 1×에서는 재현율이 -11.36 [-16.15, -6.41]%p 변했다. 대괄호는 짝지은 95% 신뢰구간이다. 독립 오차가 커질 때 오경보가 줄어든 구간에서도 놓친 사건은 늘었다.

[네 모델의 예고·확정 결과와 95% 신뢰구간](../results/tables/noise_robustness.csv) · [조건별 변화량](../results/tables/noise_robustness_paired.csv) · [복원 검산과 임계값](../results/tables/noise_robustness_audit.json)

![잡음 배율에 따른 M1, M3, M5-v2, M6-v2 성능](../results/figures/noise_robustness.png)

## 복원 검산

저장된 가중치가 없던 M6-A만 원래 설정으로 복원했다. train-0~2에서 시드 0·1·2에 각각 3개 폴드를 썼다. 저장된 특징으로 예측했을 때 원본과의 차이는 다음과 같다.

| 비교 대상 | 행 수 | 최대 절대오차 | 평균 절대오차 | 원본 지표 | 복원 − 원본 |
|---|---:|---:|---:|---:|---:|
| M6-A · OOF | 5,166,790 | 0.0 | 0.0 | AP 0.205786 | 0.0 |
| M6-A · dev | 1,718,909 | 0.0 | 0.0 | — | — |
| M6-A · val | 3,461,151 | 0.0 | 0.0 | PR-AUC_env 0.320767 | 0.0 |
| M6-v2 · val | 3,461,151 | 0.0 | 0.0 | PR-AUC_env 0.466450 | 0.0 |

과거 위치부터 전부 다시 계산한 0×에서는 E2 임베딩 원소 208개가 달랐다. M6-A 확률의 최대 차이는 3.133e-05다. M6-v2 확률은 3,461,151개 중 16개가 달랐다(최대 절대오차 0.0022573, 평균 1.848e-09). 두 임계값에서 달라진 경보는 없었고 PR-AUC 차이도 0이었다.

## v4 후보 선정

**승격 기준을 통과했다.** train-3에서 평균 선행 시간이 1.35초 이상이고 PR-AUC_env가 M6-v2보다 높은 후보만 통과한다. 선택한 후보는 같은 차량의 연속 프레임에서 `s[t] = max(p[t], 0.7 × s[t−1])`을 적용한다. 관측이 끊기면 현재 점수로 다시 시작한다.

| train-3 후보 | 상승 / 하강 계수 | PR-AUC_env | 곡선 PR-AUC_env | 평균 선행 시간 (초) |
|---|---:|---:|---:|---:|
| M6-v2 | 1 / 1 | 0.524755 | 0.293395 | 1.395 |
| 비대칭 평활 | 1 / 0.25 | 0.520571 | 0.291976 | 1.396 |
| 비대칭 평활 | 1 / 0.5 | 0.520173 | 0.288828 | 1.395 |
| 비대칭 평활 | 0.8 / 0.4 | 0.519212 | 0.287937 | 1.382 |
| 비대칭 평활 | 0.7 / 1 | 0.516338 | 0.291721 | 1.394 |
| 최댓값 감쇠 | 1 / 0.95 | 0.519199 | 0.294026 | 1.395 |
| 최댓값 감쇠 | 1 / 0.85 | 0.519396 | 0.297300 | 1.395 |
| **최댓값 감쇠** | 1 / 0.7 | 0.525170 | 0.293873 | 1.395 |

[선정 기록과 임계값](../results/tables/dev_selection_lock_v4.json)을 확정한 뒤 이 후보만 `mf_val`에서 한 번 평가했다. PR-AUC_env 차이는 +0.001460 [+0.000160, +0.003898]였다. 기존 채점 방식에서는 점수 분포에 따라 PR 곡선을 그릴 때 쓰는 임계값이 달라진다. 이 정도의 작은 차이는 임계값 간격의 영향도 받을 수 있다. **예고와 확정 모두 재현율·정밀도·F1·전체·곡선·정차 오경보 건수가 같았다.** 웹앱은 M6-v2를 유지했다. v4의 잡음 내성은 평가하지 않았다.

## 무엇을 바꿨나

[기존 IPM 검증](final-presentation-briefing.md)의 두 구간에서 보고한 중앙값을 각 구간의 중간 거리에 맞췄다. 거리 `r`의 단위는 m이다. 1×에서 위치 오차 크기의 중앙값을 `0.42 × (1.03 / 0.42)^((min(r, 35) − 27.5) / 5)`로 뒀다. 서로 독립인 두 축의 정규분포에 같은 표준편차 `중앙값 / √(2 ln 2)`를 썼다. 트랙별 상관 오차는 표준화한 오차에 AR(1) 계수 0.95를, 프레임별 독립 오차는 0을 적용했다. 시드는 20261218로 고정했다. 같은 트랙의 같은 시점에는 모든 관측 창이 같은 오차를 공유한다.

평가창 5,236,156개와 사건 176건을 고정했다. 주변 차량의 시점 tc까지의 위치에 잡음을 넣고 시야, 관심 영역, 이웃, 과거 특징 43개, E2 궤적과 임베딩, M6-A 확률, LightGBM 점수를 순서대로 다시 구했다. 시야 조건에서 빠진 창은 경보를 끈 채로 남겼다. 자차 자세와 정답 라벨은 그대로 뒀다. 정차 오경보는 기존 감사 기준에 따라 잡음을 넣기 전 관심 영역에서 `v_abs_10 < 0.5 m/s`였던 프레임의 연속 경보를 센다.

`sehyun_1130`으로 사건과 경보를 채점했다. 평가창이나 채점 사건이 있는 시나리오 23,210개에서 1,000회 복원 추출했다. 조건마다 같은 시나리오를 뽑았다(시드 42). 각 조건의 PR 곡선을 그릴 때는 기존 방식으로 점수 격자를 만들었다. M1·M3은 경보만 출력하므로 PR-AUC 칸을 비웠다. M3은 세 시드의 평균이다. 기존 정차 감사와 대조할 때는 시드 0을 쓴다.

두 거리 구간 밖의 오차와 시간 상관은 가정이다. 신뢰구간은 한 번 생성한 잡음에서 장면 구성이 바뀔 때의 불확실성만 나타낸다. 실제 영상의 검출 누락, 트랙 ID 변경과 카메라 자세 오차는 다루지 않았다. SIMPL은 평가창과 관측 길이가 다르고 전 구간 추론에 별도 GPU 시간이 필요해 이번 비교에서 제외했다.

## 재현 방법

원본 소스는 저장소에서 `mkdir -p .venv/replay` 후 `git show 1c84800:src/tsum/models/m6_mlp.py > .venv/replay/original_m6a.py`로 추출했다. 아래 명령은 팀 데스크톱의 WSL Ubuntu 26.04에서 실행했다. Python 3.14.4, PyTorch 2.15.0+cu134, LightGBM 4.7.0, RTX 5060을 썼다. 기존 실험 폴더에는 다시 실행할 수 없다. 같은 구조의 새 환경에서 코드와 원본 소스를 `$HOME/tsum_data/noise_robustness_jw/code`에 둔다. 원본 AV2 캐시, E2 체크포인트, v2 동결 파일과 팀의 GPU 잠금 파일이 필요하다.

```bash
set -euo pipefail
cd "$HOME/tsum_data/noise_robustness_jw/code"
export PYTHONPATH=$PWD/src:$PWD/scripts PATH=$HOME/venvs/tsum/bin:$PATH
export TMPDIR=$PWD/../tmp XDG_CACHE_HOME=$PWD/../cache MPLCONFIGDIR=$PWD/../mpl CUDA_CACHE_PATH=$PWD/../cuda OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
mkdir -p ../{tmp,cache,mpl,cuda}
time bash scripts/noise_gpu.sh python -u scripts/restore_noise_m6a.py .venv/replay/original_m6a.py 2>&1 | tee ../restore.log
time python -u scripts/run_noise_robustness.py score frozen 2>&1 | tee ../score_frozen.log
time python -u -c 'from tsum.eval.noise_robustness import parity; parity()' 2>&1 | tee ../parity.log
time bash scripts/noise_gpu.sh python -u scripts/run_noise_robustness.py infer clean --limit 256 2>&1 | tee ../smoke.log
time bash scripts/noise_gpu.sh python -u scripts/run_noise_robustness.py infer clean 2>&1 | tee ../infer_clean.log
python -u scripts/run_noise_robustness.py score restored 2>&1 | tee ../score_restored.log
time python -u scripts/run_noise_robustness.py score clean 2>&1 | tee ../score_clean.log
for name in ar1 ar05 ar2 iid1 iid05 iid2; do
  date -Iseconds
  time bash scripts/noise_gpu.sh python -u scripts/run_noise_robustness.py infer "$name" 2>&1 | tee "../infer_$name.log"
  time python -u scripts/run_noise_robustness.py score "$name" 2>&1 | tee "../score_$name.log"
done
time python -u scripts/run_noise_v4_gate.py 2>&1 | tee ../gate.log
time python -u scripts/run_noise_v4_gate.py --evaluate-lock-sha256 d46794dc978687f1e50a313894e6c328e793a0f565e4e73bde67d129ab909d98 2>&1 | tee ../v4_val.log
python -u scripts/report_noise_robustness.py
```

`../restored/`에 복원 가중치와 예측값, `../parity.json`에 대조 결과가 남는다. 조건별로 `../<조건>/predictions.parquet`, `../<조건>.csv`, `../<조건>_draws.npz`를 만들었다. 마지막 명령은 `../summary.md`의 표와 `results/`의 공개용 집계 파일을 생성한다.

Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0
