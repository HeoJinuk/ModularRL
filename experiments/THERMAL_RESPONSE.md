# Physical response time × real n-step DDQN / independent TD1 planning

이 실험은 완전히 관측 가능한 작은 synthetic thermal benchmark다. 관수 현장이나
교정된 온실 digital twin이 아니다. 기존 MountainCar 중력 변화 결과는 별도 보조
실험으로 보존한다. framework core, 기존 실험, paju, 사용자 notebook은 수정하지 않는다.

## 사전 고정 가설

- H1: 긴 응답에서 D(real10 + TD1 planning)의 AUC가 C(real1 + TD1 planning)보다 높은가?
- H2: 그 D−C 이득이 짧은 응답에서보다 큰가? 주 contrast는 long−short interaction이다.
- H3: 각 응답에서 D−B 차이는 어떤가? source 사전정보와 추가 계산도 포함하는 구성 비교다.

1-step TD도 Markov 상태에서 정당하다. n-step은 실제 연속 trajectory의 후속 보상과
bootstrap을 한 target에 넣는다. action/보상 재정렬, 지연 제거, POMDP 복원이나
단일 action의 효과 분리가 아니다. 긴 rollout 대조군도 없어 planning horizon 우위를
검증하지 않는다. 결과를 보고 seed/n/환경/보상을 탐색하지 않는다.

## 환경과 exact ZOH

상태는 `[Ti,Tb,sin(phi),cos(phi)]`, 행동은 즉시 적용되는 binary ON/OFF다.
`Ci*dTi/dt = k*(Tb-Ti)-h*(Ti-Tout)`,
`Cb*dTb/dt = P*u-k*(Tb-Ti)`이다.

Ci10 kJ/K, k2 kJ/(min K), P12 kJ/min; Cb는 short2 / long20 kJ/K다.
source h1, target h1.2이며 target 학습 중 바뀌지 않는다. Tout는 15+2sin(phi)°C,
phase는 매1분2π/1440씩 증가한다. 해당 분 내 Tout는 시작값을 유지한다.
4×4 augmented matrix의 scipy `expm`으로 정확한1분 ZOH Ad/Bd를 네 조합에
cache한다. 원래 상태/모델 예측에 clip을 적용하지 않는다.

reset은 Ti~U[18,24], Tb=Ti+U[0,3], phi~U[0,2π]. TimeLimit240분이며 자연종료는
항상 false다. 목표 band는 [21.5,22.5]°C,
reward는 `-max(0,21.5-Ti_next,Ti_next-22.5)`다. 에너지 비용/shaping/queue/지연/
action repeat가 없다. Q와 WM은 두 온도를 `(T-22)/10`으로 바꾸고 phase를 유지한다.
Cb/h/응답 label/source-target label은 입력에 넣지 않는다.

학습 전에 연속/이산 안정성·열수지·고정입력 평형·pulse/step response를 검사한다.
항상 OFF 대비1분ON 후OFF, 지속ON의 원단위/정규화 곡선과 t10/t50/t90·peak를
보존한다. 같은 h에서 gain P/h는 같지만 Cb가 바뀌면 transient 모양과 pulse 크기도
바뀐다. 첫1분에도 반응이 있어 pure dead time이 아니다. target Tout13에서 fullON
평형 Ti23°C라는 물리적 가능성을 RL 성공으로 세지 않는다.

## Source, WM, Q

Seed는20261025/26/27이다. 응답×seed마다 source20000개를 random/threshold
(Ti<22) 정책으로 episode별 교대 수집한다. episode%5=4를 validation으로 고정해
80/20에 근접하게 분리한다. 모든 episode와 마지막 partial을 한 partition에만 유지한다.
두 정책이 train/validation 양쪽에 있다. target probe1000개는 평가전용이다.
source/target/probe 데이터와 실제 설정·RNG·SHA를 보존한다.

현재 `MLPWorldModel`의 input validation/predict/checkpoint 계약을 subclass로
재사용한다. 기본 ReLU와4D delta/reward/termination head는 요청과 달라, 실험 adapter의
Tanh64×64와2D 온도 delta head로 바꾼다. delta std만 source train으로 fit하고 고정한다.
parent의 generic reward/termination head는 제거하고 phase/reward/false termination을
알려진 task 함수로 조립한다. `termination_logit`은 사용하지 않는 placeholder이며
planning은 정확한 false mask를 쓴다. Ad/Bd/Cb/h를 WM에 복사하지 않는다.

WM Adam.001/batch128/3000 update, 매250 source validation으로만 checkpoint를
선택한다. target probe/Q 성능은 선택에 쓰지 않는다. Q 사전학습과 source Q replay
삽입은0이다. C/D는 같은 selected WM을 복사하고 별도 빈 온라인 Adam에서 시작한다.
실제 replay128개 후 매4분 WM1회, model 생성행 fit0이다. raw 비유한은 실패,
source train 온도 범위 이탈은 계수만 기록한다. E는 long에서 target0부터 WM과
optimizer를 동결하며 같은 D의 Q0/WM0/RNG/빈 replay/빈 optimizer에서 시작한다.

Q는 현행 ModularRL Model/DoubleDQNLearner/bootstrap/TD0/NStep/update rule을
재사용한다. 기존 MountainCar adapter는 action3/2D를 가정하므로 실험용4D/action2
loss와 factory를 분리한다. factual replay는 기존 add/TD1 sample과 경계 계약을
재사용하고 n10 sample만 동일한 지원에서 직접 추출해 capacity×n 스캔을 피한다.

Q64×64 Tanh, Adam.001/eps1e-8, SmoothL1, batch64, clip10, gamma.99,
replay20000, starts512, 매4분 Q Adam1회, target sync500 실제분이다.
모든 응답/arm에서 같은 seed의 Q0와 transform은 동일하다. epsilon1→.05를 처음
20% 동안 선형 감소하고 이후 유지한다. real n은1/10이다. uncorrected off-policy
n-step이며 TimeLimit의 실제 final next observation으로 bootstrap하되 reset과 잇지 않는다.

Planning K1/beta1/batch64는 실제 replay origin/action의 독립1-step이다.
imagined→imagined chain과 planning simulator query는0이다. direct가10이어도 planning
DDQN target은1-step이다. 같은 Q/target에서 두 gradient를 합하고 clip 후 Adam1회다.
WM은 별도 optimizer로 실제 데이터만 fit하며 Q loss는 WM으로 역전파하지 않는다.

## Freeze, profile, 실행 순서

`design_manifest.json`과 SHA를 물리/WM 학습 전에 저장한다. 환경/seed/n/평가/metric과
60000→30000의 timing-only 규칙이 들어간다. baseline/Dyna 각4000step profile에서
warmup1000 이후 실제 optimizer/planning/WM 업데이트 속도로만27조건 비용을 예상한다.
예상이7200초를 넘으면 주요 학습 전에만 모두30000으로 줄인다. 그렇지 않으면
60000을 유지한다. final `manifest_frozen.json`에 실제 공통 budget과 source/config SHA를
기록한다. worker 시작 후 scientific source/config 변경을 거부한다.

CPU2로 seed별 short A/B/C/D, long A/B/C/D를 모두 완료한 뒤 다음 seed로 간다.
주24개 후 long E3개다. source/pretrain/main worker 합계 상한7200초이며 실제 wall과
전체 elapsed/profile/validator 시간을 구분한다. worker active receipt는 중단 후 비용을
무시하고 재개할 수 없다. resume은 환경·Q/WM·optimizer·replay·RNG·counter를 보존한다.

평가는 독립 환경/고정10 reset seed/240분/epsilon0/no-grad다. checkpoint0/10/25/50/75/
100%에서 reward/minute, band fraction, Ti MAE, above/below, ON분/연속ON 길이를
기록한다. 마지막 checkpoint가 최종이다. AUC는 고정 지점의 사다리꼴적분 / target
budget이다. eval의 RNG/replay/optimizer/환경 비간섭을 fingerprint로 확인한다.
항상 OFF/ON/threshold는 동일 초기조건의 맥락이며 학습 정답이나 선택 기준이 아니다.

Seed3개가 반복 단위다. seed별 paired 효과와 mean/sampleSD를 함께 보존하고 평가
분/episode를 독립 학습으로 세지 않는다. long D>C만으로 H2까지 성립하지 않는다.
interaction도 일관되게 양수인지 따로 확인한다. 음성·혼합 결과를 숨기지 않는다.

## 실제 run과 재현

실제 run은 `runs/thermal_response/20261017_064239`다. 고정 설정/manifest/source/transform,
raw trajectory/model/Q checkpoint·optimizer/RNG/replay resume, evaluation/WM metrics,
physics CSV, worker/query/gradient ledger와 실제 validator를 새 run에만 저장한다.
출력 없는 notebook/보고서 실행기는 저장된 CSV/JSON/PNG만 읽는다.

기존 runtime은 `/Users/labuser/Documents/ChatGPT/논문연구/paju/preprocessing/irrigation_qc/.venv/bin/python`이며
새 패키지/Modelica 설치 없이 읽어 사용한다. 저장소 루트에서 다음을 실행한다.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.thermal_response_run --prepare-only
python -m experiments.thermal_response_run --profile-only --run NEW_RUN
python -m experiments.validate_thermal_response --smoke-only --run NEW_RUN
python -m experiments.thermal_response_run --worker-only --run NEW_RUN
python -m experiments.validate_thermal_response --tests-only --run TEST_OUTPUT
python -m experiments.validate_thermal_response --run runs/thermal_response/20261017_064239
python -m experiments.thermal_response_report --run runs/thermal_response/20261017_064239
python notebooks/benchmarks/execute_thermal_response.py --run runs/thermal_response/20261017_064239
```

인수 없는 `python -m experiments.thermal_response_run`은 새 prepare/profile/smoke/worker를
순서대로 실행한다. 완료된 worker를 다시 학습하거나 기존 run에 덮어쓰지 않는다.

관련 fixture와 실제-run 검증은 구분한다. 후자는 실제 target/batch/gradient/수동Adam,
source SHA/scale, WM parameter L2와 optimizer step, E 불변, 마지막 checkpoint의
10episode action SHA/return 재현까지 확인한다. 기존 관수 원자료의 대규모 SHA 검사는
하지 않는다. 코드·config·테스트·문서·출력 없는 notebook만 명시적으로 stage한다.
raw/output/model/checkpoint/cache/사용자 변경은 commit하지 않으며 push/API수집/장치명령은0이다.

## 참고 근거

열저항·열용량 network를 통한 열전달/축열 표현은
[Bacher & Madsen2011 저자원고](https://backend.orbit.dtu.dk/ws/portalfiles/portal/126769045/modelselection09.pdf)와
[LBNL Modelica RC UsersGuide](https://simulationresearch.lbl.gov/modelica/releases/latest/help/Buildings_ThermalZones_ReducedOrder_RC_UsersGuide.html)를 참고했다.
이 benchmark의 회로/상수는 해당 문서의 실측 추정값이 아니라 사용자 지시로 사전 정의한 값이다.

## 완료 결과

주24개와 보조E3개, 합계27/27개 모두60000분으로 완주했다. 실패/partial/미실행은0이다. 학습 phase 합계 3265.593초로 상한7200초 이내다.

가설별 paired AUC 차이는 다음과 같다. 값은 학습 seed3개의 mean±sample SD이며 양수는 D(또는 long interaction)에 유리하다.

| Contrast | Mean±SD | Positive seeds |
| --- | --- | --- |

| D-C_short | +0.020601 ± 0.037609 | 2/3 |

| D-C_long | +0.039250 ± 0.158773 | 2/3 |

| response_interaction_Dyna | +0.018649 ± 0.196381 | 2/3 |

| response_interaction_DDQN | +0.094181 ± 0.180191 | 2/3 |

| D-B_short | +0.195317 ± 0.028891 | 3/3 |

| D-B_long | +0.043042 ± 0.052210 | 2/3 |

| D-E_long | -0.012952 ± 0.005013 | 0/3 |


긴 응답의 D−C는 평균 양수지만 seed 방향이 혼합됐다. Response interaction도 일관되지 않아 느린 응답에서 n-step 이득이 더 크다는 가설을 확정하지 않는다. Model-free n10은 short에서3seed 모두 n1보다 AUC가 낮았다. D−E도3seed 모두 음수였다. Target-probe 예측오차 감소를 제어 AUC 이득과 혼동하지 않는다.

실제 환경 query는 2,222,249회다. Source120000 / target1620000 / probe6000을 따로 셌으며 평가·profile·fixture·validator·고정정책 query도 포함했다. Q Adam 401,571, WM pretrain 18,000, 온라인 WM 179,628, imagined rows 14,278,080다. Planning 환경 query와 imagined chain은0이다.

관련 pytest141 passed/22 skipped, 실제 validator 27/27 pass. 보호파일 152개 변경0이다. Source WM6개, target-adaptive WM12개, target-frozen WM3개, target Q27개를 별도로 보존했다.

ELI5 notebook은6code cell/5embedded figure, 오류0, 새학습/모델로드/추론/환경step0이다. 그림5개를 시각검토했고 겹친action선을정책별ON띠로정리했다. 첫 표현도 `presentation_first_pass/`에 보존했다. 전체 HTML의 browser screenshot은 local file URL 정책 때문에 수행하지 않았으며 notebook 실행·HTML 구조검사·PNG 시각검토와 구분한다.

`paper/01_physical_response.{png,pdf,svg}`, `paper/02_fast_slow_learning.{png,pdf,svg}`, `paper/table1_summary.{csv,md}`와캡션이논문용결과다. 논문DOCX는작성하지않았다.
