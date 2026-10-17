# Real target horizon × recursive model planning horizon

기준 HEAD `3d95a7d`, 기준 run `runs/thermal_sweep/20261017_092316`을 보존하는
post-hoc paired 후속 variant다. 기존 결과를 본 뒤 설계했으며 기존 learner seed3개를
재사용한다. 새 평가 reset을 사용해도 새로운 독립 learner seed 확인이 아니다.
원래 독립1-step planning 결과를 이 variant로 교체하지 않는다.

## 고정 설계와 원래 경로와의 차이

| arm | real_n | planning_horizon | 처리 |
| --- | --- | --- | --- |
| DDQN1 | 1 | 0 | 기존 A |
| DDQN10 | 10 | 0 | 기존 B |
| R1P1 | 1 | 1 | 기존 C |
| R10P1 | 10 | 1 | 기존 D |
| R1P10 | 1 | 10 | 신규 |
| R10P10 | 10 | 10 | 신규 |

각 arm은 short/long×20261028/29/30이다. 캐시24개/신규12개, 신규조건당60,000분,
정상 완료 시 신규 target720,000개다. E/F/G는 기존 참고 결과로만 보존한다.
고정 순서는 seed 오름차순→long→short→R1P10→R10P10이다.
새 n/beta/보상/seed 탐색이나 성능을 본 뒤 설정 변경은 하지 않는다.

기존 fully observed 4D thermal, exact1분ZOH, binary즉시action, TimeLimit240,
Cb short2/long20, sourceh1→stationary targeth1.2, [21.5,22.5]band 이탈의 음수 reward,
Q/WM Tanh64×64, gamma.99, QAdam.001/eps1e-8/SmoothL1/batch64/clip10,
replay20k/starts512/4factual분마다Q1회/500factual분targetsync,
epsilon1→.05(최초12k분), WM128ready/4분마다batch128Adam.001를 유지한다.
Source20k·split·source-train scale·selectedWM0·Q0는 응답×seed별 기존 파일을 SHA로
검사하여 재사용한다. 신규 source수집/WM사전학습/Q사전학습/sourceQreplay삽입0이다.
각 신규 arm은 동일한 Q0/targetQ0/WM0/빈onlineoptimizer/빈replay/RNG에서 시작한다.
최종60kQ/WM에서 이어 학습하지 않는다.

## Recursive planning 계약

K1/beta1/시작 origin64개를 유지하며 Hp10을K10이나Adam10번으로 바꾸지 않는다.
첫 `(s0,a0)`는 TD1 factual replay에서 기존과 같은 RNG와 sampling pool로 추출한다.
첫 action은기록값, j>=1은 같은 update 전 online Q의 greedy argmax다. Tie는 기존
argmax의 최소 index다. Epsilon/action repeat를 중간에 넣지 않는다.

각 step은 WM 예측 next state를 다음 입력으로 쓴다. Known clock rotation과 예측Ti의
같은 native reward 식을 쓴다. 실제 다음 상태·실제 미래 reward·real n의 future
readiness를 사용하지 않는다. Intermediate state/action/reward를 저장하되 origin당
하나의 planning target/loss만 만든다.

`y_plan = sum(gamma**j * r_hat_j) + gamma**mp * nonterminal * Qtarget(s_hat_mp,argmax Qonline(s_hat_mp))`

Actual `mp=min(Hp,240-origin_minute)`. Replay minute은0-based이며239에서mp1,
238에서mp2다. TimeLimit은 predicted endpoint로 bootstrap하고 reset과 잇지 않는다.
Thermal natural terminal은 false다. 별도의 mock terminal 회귀에서는 해당 step에서
멈추고 bootstrap을 끈다. No clipping/offset/trust gate, source 범위 이탈은depth별계수,
raw nonfinite는실패로보존하고 P1으로대체하지 않는다.

Rollout 동안WM/Q/target을고정하고모든imaginedtensor/target을Qloss에대해detach한다.
기존같은Q에서real+planning gradient를합해clip후Adam한번이다. WM은기존순서대로
factualTD1만fit한다. Model전이를factualclock/targetsync/WMfit횟수에더하지않는다.
Real중간행동은behavior, imagined중간행동은greedy라horizon이같아도정책이일치하지않는다.

## 캐시와 기존 실패 관련성

원본 config/science/source/scale/Q0/WM0/초기RNG/optimizer/replay와저장된11개checkpoint를
대조한다. Hp1의계획batch·target·loss·gradient·수동Adam이기존과같은지unit와실제C/Dtrace로
검사한다. 캐시24개는재학습하지않고새평가만한다. 과거누락trace를새로만들지않는다.

기존 NumPy bool 실패는 `Transition.to_batch`의numpy scalar→`torch.as_tensor` 경로다.
이번actualarrayreplay는ownednumpyboolarray→`torch.from_numpy`로batch를직접만든다.
해당메서드를실패시키는patch하에서actualtarget/QA를검사하고maskdtype도대조한다.
단지기준HEAD에서도실패한다는이유로무관하다고판정하지않는다.

기존 MC truncation 실패는terminated-only `TabularMCControlLearner` 예제경로다.
이번TD/DDQN은그learner를호출하지않으며thermal자연종료false/TimeLimittrue와
actualfinalendpointbootstrap을unit및실제batch·원자료lineage로검사한다.
이확인은일반framework의scalar변환/MC문제를교정했다는뜻이아니다.
Notebook/import실패를고치기위한core/PPO/기존notebook수정은범위밖이다.

## 평가·통계·원인 해석

기존940001..940010은pairedreference로보존한다. 새980001..980010은source/train/probe/
이전reference/validation/holdout/profile의실제resetnamespace및float32초기vector충돌을
검사해동결한다. A/B/C/D의실제11개checkpoint와신규두arm을모두같은새목록에서평가한다.
평가는240분×10episode/epsilon0/no-grad/별도env·RNG다. Checkpoint는
0/500/1000/2000/4000/6000/10000/15000/30000/45000/60000이며final60k를쓴다.

Primary는새목록long `Delta_P10=R10P10−R10P1`의denseAUC/60000이다.
Secondary는short같은차이, `R10P10−R1P10`, `R1P10−R1P1`, `R10P1−R1P1`,
`(R10P10−R10P1)−(R1P10−R1P1)`, real효과의long−shortinteraction,
R10P10−DDQN10과R1P1이다. Coarse6지점/early0..15k/finalreward·band·TiMAE·ON분·연속ON은
별도다. 불리한dense결과를다른지표로대체하지않는다.

반복단위는재사용한learnerseed3개다. 원값/pairedmean/sampleSD/방향/실제completepair수를
저장하며`real_n`,`planning_horizon`,`n_seeds`를구분한다. Episode/분/imagined행을독립반복으로
세지않고p-value/CI/보편적우위를주장하지않는다. 부분조건은필요한contrast에서만제외한다.

R10P10이R10P1보다좋아도새P10variant의결과다. R10P10<=R1P10이면planning10에서realn추가이득은
관측되지않은것이다. Horizon뿐아니라중간정책·modelerror·계산량도변해기존실패의단일원인을
확정할수없다. Fullyobservedstationarysyntheticthermal결과이며현장성능/CAP전체해결증거가아니다.

## 실제 진단·비용·검증

첫update512와고정checkpoint인근실제batch를저장한다. Realm/planningmp/gamma**m,
reward합/bootstrap/target/TDerror/Qgap(action별), real/planning/합산gradient norm·cosine·clip,
origin/첫factualaction/전체imaginedstate-action-reward/greedy/endpoint를검사한다.
Norm0cosine은NA다. 전체horizon/depth계수와선정trace를분리해저장량을제한한다.

WMparameterL2/optimizer/factualfitID범위/공통source·targetprobeMAE를기록한다.
WM0/고정checkpoint의teacherforced/free-run오차는첫재사용seed의기존factualactionprobe로
H1/3/5/10/20/30을동일30분지원origin에서평가한다. Greedyimagined경로의counterfactual
정답은없어정확도NA다. 예측진단은fit0/환경query0이며추가forward를별도계수한다.

CPU2threads/기존runtime/신규패키지0. Worker상한7200초에profile을포함한다.
Timing-onlyprofile은별도seed20390011과기존첫seedQ0/WM0/source를재사용한다.
성능평가0이며예상이상한을넘어도target60k를줄이거나seed를교체하지않고실제cap에서
partial/not_run을보고한다. Origin/target/모델전이/greedyforward/QAdam/WMgradient를분리한다.
Hp10은fullorigin64개당모델전이640개지만TimeLimit실제단축을반영한다.

Cellresume는환경/Q/WM/optimizer/replay/RNG/counter를보존한다. 실제800분smoke를640분에
중단한뒤재개해연속800분과일치하는회귀가있다. 전체worker비정상종료시activephase의
wall시간receipt를보존·정산해야재개하며중단비용을누락시키지않는다. 완료cell은skip한다.

Actualvalidator는Hp1캐시동등성, Hp10chain/greedy/경계/단일target/detach/factualWM,
독립target수식과수동Adam, factualsyncclock, 최종checkpointaction/return재현,
보호SHA와frozenmanifest를검사한다. Fixture통과와actual-run통과, 실험가설의지지를구분한다.

## 재현과 전달

실제run: `runs/thermal_planning/20261017_143441`.
Python은`/Users/labuser/Documents/ChatGPT/논문연구/paju/preprocessing/irrigation_qc/.venv/bin/python`이다.
저장소root에서아래명령의python을해당runtime으로바꾼다.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.thermal_planning prepare
python -m experiments.thermal_planning profile --run NEW_RUN
python -m experiments.validate_thermal_planning --smoke --run NEW_RUN
python -m experiments.thermal_planning worker --run NEW_RUN
python -m experiments.validate_thermal_planning --run NEW_RUN
python -m experiments.thermal_planning_diagnostics --run NEW_RUN
python -m experiments.thermal_planning_report --run NEW_RUN
python notebooks/benchmarks/execute_thermal_planning.py --run NEW_RUN
```

run에manifest/기존선택이력/초기값·checkpointSHA/status/paired지표/query·gradient·timeledger/
진단/검증결과/checkpoint를저장한다. Notebook·HTML은저장CSV/JSON/그림만읽고모델로드·새추론·
fit·환경step을수행하지않는다. 그림·HTML의실제검수범위를delivery_validation.json에구분한다.
논문용PNG/PDF/SVG/표/캡션은paper/이며논문DOCX나기존보고서는수정하지않는다.
코드/config/tests/docs/output-free sourcenotebook만명시적으로commit한다.
Raw/output/model/checkpoint/사용자변경은stage하지않으며push/API/장치명령0이다.

[Janner et al.2019 MBPO](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html)는
model사용길이와bias의trade-off에관한설계배경이다. 이번DDQN·thermal에서Hp10의우위를보장하지않는다.

## 실제 완료 결과 — 2026-10-17

신규12개/캐시24개, 총36개 조건이 모두60,000분을 완료했다. 실패·partial·not_run은0이다.
Worker는profile포함4302.604초로7,200초상한 이내다.
Source수집·WM사전학습·Q사전학습 신규0이다. 기존 run·source·WM/Q 및사용자변경은 보존했다.

아래는새평가980001..980010의paired dense AUC 차이다. 반복 단위는같은learnerseed3개이며
mean±sample SD와양수방향 수다. 원래940001..940010의reference는 별도보존했다.

| contrast | mean ± sample SD | n_seeds | positive |
| --- | --- | --- | --- |
| Delta_P10_long | +0.120102 ± 0.054173 | 3 | 3/3 |
| Delta_P10_real1_long | -0.010308 ± 0.042238 | 3 | 2/3 |
| Delta_P10_real1_short | -0.085851 ± 0.032971 | 3 | 0/3 |
| Delta_P10_short | -0.936470 ± 0.545508 | 3 | 0/3 |
| R10P10_minus_DDQN10_long | +0.057188 ± 0.026434 | 3 | 3/3 |
| R10P10_minus_DDQN10_short | -0.660409 ± 0.440835 | 3 | 0/3 |
| R10P10_minus_R1P1_long | +0.028998 ± 0.099354 | 3 | 1/3 |
| R10P10_minus_R1P1_short | -0.976298 ± 0.534118 | 3 | 0/3 |
| interaction_2x2_long | +0.130410 ± 0.077072 | 3 | 3/3 |
| interaction_2x2_short | -0.850619 ± 0.554731 | 3 | 0/3 |
| real_effect_P10_long | +0.039306 ± 0.099391 | 3 | 2/3 |
| real_effect_P10_short | -0.890447 ± 0.543561 | 3 | 0/3 |
| real_effect_P1_long | -0.091104 ± 0.057227 | 3 | 0/3 |
| real_effect_P1_short | -0.039828 ± 0.011904 | 3 | 0/3 |
| real_effect_response_interaction_P1 | -0.051276 ± 0.060208 | 3 | 1/3 |
| real_effect_response_interaction_P10 | +0.929753 ± 0.587188 | 3 | 3/3 |

Long의P10 variant는P1보다3seed모두개선됐으나, planning10에서 real10−real1은2/3양수로혼합됐다.
R10P10−R1P1 long은1/3양수이며전체기준선우위를확정하지않는다. Short는P10 variant가3/3악화됐다.
양의real-horizon long−short interaction은short의큰악화도포함하므로long의강한추가이득으로
대체해석하지않는다. 결과는사후동일seed비교이고통계적확증·원래P1설계성공·단일horizon원인·현장성능이아니다.

초기new-list 평가의shortR10P10은1k/2k/4k/6k/10k에서각각30episode모두240분ON이었다.
LongP1의1k에는30중19개가전체OFF였고P10은0개였다. 동일3learnerseed×10공통reset의
기술관측이며30독립실험이나강제actionrepeat가아니다. 실제지정batch의gradientcosine과
예측오차를그원인의확정이나새beta선택에사용하지않았다.

신규target 720,000, QAdam 178,476, WM온라인gradient 179,628.
Planning origin/target은각각11,422,464/11,422,464개,
모델전이는112,090,556개, 평균actualmp는9.813168다.
실제imaginedchain origin 11,375,220, links 100,668,092이고
planning환경query는0이다. Model전이수를독립환경interaction/실험반복으로세지않았다.
신규환경query는train720,000/new-list950,400/reference316,800,
profile8,000은별도이며profile시간은worker에포함한다. Validator172,800/조기검증4,800,
진단환경query0을별도로계수했다. 과거source120,000/pretrain18,000과cachedtarget1,440,000은신규가아니다.

관련pytest176passed/22skipped. 파일기반진입점전체pytest2542passed/229skipped/9failed.
처음stdin전체실행의13개실패는별도보존했고spawn진입점문제를수정한뒤async/PPOsubset이통과했다.
최종9개실패는이전10개실패목록의부분집합이며, core/example119개SHA변경0을확인했다.
일반NumPyboolscalar변환·MCcontrol·notebook/subprocessimport문제를수정했다고주장하지않는다.
Actualvalidator36/36pass, 보호3694개SHA변경0.
Hp1actual동등성, Hp10실제chain/중간greedy/actualendpointDDQN/target/gradient/수동Adam,
초기값·첫512분trajectory동등성/최종checkpoint의두목록action-return재현을확인했다.

Report: `report.md`; pairedraw/summary: `paired_seed_effects.csv`/`paired_summary.csv`;
조건·예산·진단: `condition_summary.csv`, `actual_horizon_histograms.csv`,
`cell_compute_costs.csv`, `batch_action_diagnostics.csv`, `early_policy_observations.csv`,
`early_recorded_batch_summary.csv`, `query_compute_ledger.json`.
Source/manifest/checkpointSHA와최종전달범위는`artifact_manifest.json`/`delivery_validation.json`이다.
ActualPNG5개를시각검수했고notebook5codecell/5내장그림의실행·HTML구조를검증한다.
전체HTML의browser screenshot검수는하지않았다. Source notebook은output-free다.
ELI5는`notebook/thermal_planning_eli5.html`, 논문용그림·표·캡션은`paper/`다.
