# Thermal real Tree Backup + independent one-step planning

기존 A(real1+plan1)를 최종 reward에서 일관되게 능가하지 못했다. short의 AUC는 C−A/C−B 모두3/3 seed 양수이고 long은 두 비교 모두1/3 seed만 양수다. 결과는 post-hoc exploratory이며 독립 learner 반복은3개다.

## 실제 고정 비교

| response | contrast | final reward/minute mean ± sample SD | positive seeds |
|---|---|---:|---:|
| long | C-A | +7.2724894e-06 ± 1.25963211e-05 | 1/3 |
| long | C-B | +0.001131765 ± 0.00181528012 | 2/3 |
| short | C-A | +0 ± 0 | 0/3 |
| short | C-B | +9.69323997e-08 ± 1.67891841e-07 | 1/3 |

A=기존 real DDQN1+독립 model1, B=uncorrected real DDQN10+독립 model1, C=현재 online greedy/target 평가 Tree Backup 최대10+독립 model1. short/long, learner20261028/29/30, 각60000 interaction, common reset980001..980010 및 checkpoint0/500/1000/2000/4000/6000/10000/15000/30000/45000/60000을 유지했다. A/B12조건은 소스·환경·초기값·스케줄·checkpoint/evaluation provenance 동등성 확인 후 재사용했고 C6조건만 새로 학습했다.

C의 real target만 바꾸고 RC 환경/reward/epsilon/cold Q/source-pretrained WM/online factual WM 적응/replay 및 n-window eligibility/단일 Adam/K1·β1을 유지했다. origin action에는 π를 곱하지 않는다. 후속 행동이 현재 online greedy와 처음 달라지면 그 행동 직전 상태로 bootstrap한다. random branch여도 현재 greedy와 같은 행동이면 유지한다. TimeLimit은 마지막 실제 관측으로 bootstrap하며 자연 terminal만 차단한다. planning은 독립 factual origin/action의 model1이고 oracle query나 model chain이 없다.

## 유효 길이와 제어

- long: 고정 sampled batch1920행의 평균 ℓ=2.936458, ℓ≤2=61.562%, ℓ≥10=6.094%.
- short: 고정 sampled batch1920행의 평균 ℓ=3.717708, ℓ≤2=51.979%, ℓ≥10=14.323%.

ℓ은 실제 사용한 보상 수다. 표본 checkpoint에 대한 기술 통계이며 전체 update 빈도로 일반화하지 않는다. reward-prefix/bootstrap 및 같은 origin·frozen Q의 uncorrected target 차이, age/mismatch/boundary는 CSV에 저장했다. ℓ이 짧은 표본이 많으므로 긴 지연 보상을 직접 전달해 해결했다고 주장하지 않는다. 최종 reward가 같아도 온도·행동·MAE는 달라질 수 있다.

AUC는 실제 지정0..60000 평가 평균 reward/minute를 interaction 축에서 사다리꼴 적분/60000으로 정의한다. extrapolation은 없다. band90 도달은 두 연속 checkpoint에서 평균 band≥90%가 되는 첫 시점이며 둘째 시점에서 확인하고 미도달은60000 censored다. 최종 checkpoint는 항상60000이다. mean/SD는 learner 단위이며 p/CI를 만들지 않았다.

## 검증과 비용

18/18조건 완료(cached12/new6); partial/failed/blocked 조건0. source 수집 및 WM 사전학습 신규 실행0회이며 기존 source120000 transition·probe6000 및 WM pretrain18000 update 정보는 별도 예산 표에 있다. profile4000 interaction은 본 fit 초기값에 재사용하지 않았다. profile+fit worker=1377.910866s/7200s, 신규 본 fit360000 interaction, 평가158400 query, 독립 validator187200 query, planning 환경 query0이다.

독립 실제 target3840행, 수동 Adam, factual replay(각 C 마지막20000행), WM weight change/optimizer/scaler, frozen checkpoint78회 평가 및 보호 SHA673개 통과. 관련 회귀64개와 최종 전용13개 통과. 전체 회귀2561 passed/229 skipped/9 failed이며9개 모두 이전에 있던 notebook/Gridworld/Transition conversion 실패와 정확히 일치한다. 새 회귀 실패0개다. 사용자 프로토콜의 무관 실패 수정 범위 제외에 따라 관련 경로 검증을 근거로 이번 파일만 commit한다.

준비 단계의 중복 metadata key1회와 worker active 장부 오류1회는 본 fit 이전에 수정됐고 해당 시도에서 장기 fit interaction0회였다. 실패 영수증과 별도 failed preparation 디렉터리를 보존했다. 비용 장부는 모든 fixture·early validator·report/notebook 시도를 구분한다. 초기 구현/조사, failed preparation의 일부 wall, Python import 및 profile 마지막 serialization 등 완전히 계측하지 못한 시간은 unknown으로 공개한다. 측정 pipeline elapsed와 resource wall 합계는 다르며 평가 subset 시간을 이중 합산하지 않는다.

## 결과 파일과 재현

`runs/thermal_tree_backup/20261020_114451/`에 config/manifest/source freeze/cache_equivalence/provenance/protected SHA, checkpoints/resume, raw/metrics/paired differences, source information/cost ledger, 실제 target examples/validator, 네 그림 및 report.md를 저장했다. raw/run/checkpoint는 commit하지 않는다.

실행 notebook: `notebook/thermal_tree_backup_eli5.executed.ipynb`; 독립 HTML: `thermal_tree_backup.html` 및 `notebook/thermal_tree_backup_eli5.html`. notebook은 CSV/JSON/PNG만 읽고 재학습·환경 step·추론을 수행하지 않는다. PNG4개를 시각검수했고 SVG/HTML 전체를 별도 시각검수했다고 주장하지 않는다. HTML은 embedded assets/scripts 구조를 검사했다.

```sh
cd "/Users/labuser/Documents/ChatGPT/Modular RL"
PY="/Users/labuser/Documents/ChatGPT/논문연구/paju/preprocessing/irrigation_qc/.venv/bin/python"
RUN="runs/thermal_tree_backup/20261020_114451"
"$PY" -m pytest tests/test_thermal_tree_backup.py -q -p no:cacheprovider
"$PY" -m experiments.validate_thermal_tree_backup --run "$RUN"
"$PY" -m experiments.thermal_tree_backup_report --run "$RUN"
"$PY" notebooks/benchmarks/execute_thermal_tree_backup.py --run "$RUN"
```

validator 명령은 frozen 추론·평가를 재실행한다. report/notebook 명령은 저장 데이터만 읽는다. 새 별도 재학습은 `python -m experiments.thermal_tree_backup prepare`→`profile --run NEW_RUN`→`worker --run NEW_RUN`으로 명시적으로 시작하며 기존 run을 덮어쓰지 않는다. source/target/optimizer/RNG/replay resume 검사를 통과했고 CPU2·기존 dependency를 유지했다.

현재 double-network target은 neural Dyna의 실험적 surrogate다. [Munos et al.2016](https://arxiv.org/html/1606.02647)의 tabular 정리를 이 설정의 수렴 보장으로 쓰지 않는다. [Fedus et al.2020](https://proceedings.mlr.press/v119/fedus20a.html)도 uncorrected n-step의 경험적 이득을 보고하므로 보정의 우월성을 전제하지 않는다. short/long은 열응답 형태도 바꾸는 simulator 설정이며 pure deadtime, 현장 효과 또는 off-policy bias 단독 원인 증명으로 해석하지 않는다.
