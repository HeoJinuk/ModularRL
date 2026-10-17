# Thermal n sensitivity and independent confirmation

이 문서는 기존 `b18fae9`, `runs/thermal_response/20261017_064239`를 보존하는 후속 계약이다.
기존 27개 n1/n10 결과를 이미 본 뒤 추가한 사후 민감도 분석이며 원래 사전등록이 아니다.
물리·reward·Q/WM·off-policy·단일 combined Adam은 `THERMAL_RESPONSE.md` 및 원본 frozen
manifest가 기준이다. Framework API, 기존 runner, MountainCar/관수 입력은 수정하지 않는다.

## 동결과 선택

`thermal_sweep_config.json`과 `amendment_frozen.json`에 n={1,3,5,10,20,30,60,100},
원래 탐색 seed20261025/26/27, validation930001..930010, fresh confirmation 기본
20261028/29/30, holdout940001..940010 및 실제 namespace/초기 상태 검사 결과를 저장한다.
Fresh seed는 기존 target status를 검사하여 미사용 연속3개로 확정한다.
Consecutive 학습 seed의 episode reset 시퀀스는 기존 `seed+offset+episode` 규칙 때문에
일부 겹친다. 독립 반복 단위는 새로 초기화한 learner seed이며 episode를 독립 실험으로 세지 않는다.
Validation/holdout reset seed와 실제 float32 초기 상태는 source/train/probe/reference와
겹치지 않는지 검사한다. Source WM 선택은 episode%5=4 source validation만 사용한다.

n100 DDQN/Dyna의 별도 seed20390001 timing profile을 먼저 실행한다. Policy 평가는0이다.
Steady update 실제 속도에30% 여유 및 serialization/평가/source reserve를 더해105개
신규 학습 비용을 예상한다. 21,600초를 넘으면 탐색 첫2seed만 사용하는 timing-only
fallback을 본 학습 전에 한 번 동결한다. 모든 cell60,000분, n/응답/알고리즘 전체를 유지한다.
2seed일 때 grid64=cache16+new48, fresh main24+long ablation9=신규81개다.
3seed이면 grid96=cache24+new72, fresh main24+ablation9=신규105개다.
과거 third-seed n1/n10과 frozen n10은 별도 reference만 남긴다.

기존 n1/n10의 physics/reward/budget/initial Q/WM/transform/빈 online optimizer·replay,
RNG/update/evaluation/checkpoint/input SHA를 확인하고 동일 cell은 재학습하지 않는다.
원래6개 checkpoint가 모두 있어야 validation을 추가한다. 캐시 원본 path/SHA와
`cached_complete`/`new_complete`를 구분한다. 원래 실제 QA trace512/30000/60000 외의
과거 gradient 진단은 NA이며 최종 가중치로 과거 trace를 만들지 않는다.

모든 grid checkpoint를 새 validation10episode에 평가한다. 응답×알고리즘별
seed-mean coarse AUC를 최대화하는 n_best, n>1 중 n_plus를 고르고 정확한 동률은 작은 n이다.
`common n* = long adaptive Dyna n_plus`를 selection input CSV/SHA/code/초기조건과 함께
동결한 다음에만 fresh target 학습을 시작한다. n_best=1인 결과도 그대로 보고한다.
Reference test72001..72010과 fresh holdout은 selector 입력이 아니다.

## 확인과 ablation

새 seed3개×short/long×A/B/C/D=24개다. A=DDQN1, B=DDQNn*,
C=pretrained adaptive Dyna1, D=pretrained adaptive Dynan*다. 응답×새seed마다 source20,000과
최대3,000update WM을 한 번만 준비한다. Q 사전학습/source Q replay 삽입은0이다.
동일 seed Q0/targetQ0/관련 RNG/빈 optimizer·replay, C/D 동일 selected WM0에서 시작한다.
Source h1→stationary target h1.2이며 1분 exact ZOH와 즉시 binary action을 유지한다.

Fresh holdout 지점은0/500/1000/2000/4000/6000/10000/15000/30000/45000/60000이다.
11개 실제 지점 dense AUC/60000이 primary, 원래6개 coarse AUC/60000,
0..15000 dense AUC/15000, 고정60,000 최종 지표를 별도 계산한다.
Old 곡선을 보간해 관측한 dense 값이라고 쓰지 않는다. Best holdout checkpoint를 고르지 않는다.

Long/같은 n*/같은 새 seed에서 E/F/G 각3개를 추가한다.
E=selected pretrained WM target0부터 동결, F=별도 RNG(seed+800090) random weights에서
factual 적응, G=WM 대신 추가 factual TD1 batch다. F는 source-train delta std를 공유하므로
source 정보가 전혀 없는 모델이라는 뜻이 아니다. G도 batch64/K1/beta1, 합산→clip→단일
Q Adam이다. Q update/추가 batch 통제이며 WM 비용까지 같은 wall-time 통제가 아니다.

모든 adaptive WM은 자기 factual TD1 replay로만 fit한다. Planning은 실제 origin/action에서
독립1-step 하나이며 predicted-state chain0, simulator planning query0이다. Q loss가 WM으로
전파되지 않는다. 실제 SHA뿐 아니라 parameter L2/optimizer step/fit rows로 적응을 확인한다.

## n target·진단

`sum(gamma**i*r_i) + gamma**m*nonterminal*DDQN_bootstrap(actual endpoint)`를 사용한다.
정상 m=n, 관측된 boundary가 먼저 오면 m<n이며 TimeLimit은 실제 final obs로 bootstrap한다.
Natural terminal에서는 bootstrap0, reset stitch0, 미관측 suffix 제외, overwrite 지원을 검사한다.
TD1 WM/planning 지원은 n-window 지원과 독립이다. gamma=.99, target sync500 factual step이다.
Uncorrected off-policy이며 IS/Retrace/lambda 등의 새 알고리즘은 넣지 않는다.

신규 모든 Q batch의 m histogram/full/short fraction, reward term 사용량, eligible origins,
update/skip를 저장한다. Gradient/target/replay 진단 batch는 첫 실제 update512와 고정checkpoint
이상 첫4배수 update로 미리 정한다. 기존 combined backward에서 real/total gradient를 복사하고
extra=total−real로 계산하므로 추가 backward0이다. Cosine의 zero-norm은 NA다.
Reward/bootstrap항과 TDerror scale, age/episode 위치, clip비율을 저장하되 결과에 따라 beta를 바꾸지 않는다.
Gradient 계산과 평가는 training RNG/replay/optimizer를 바꾸지 않음을 검사한다.

공통 source-val/target-probe Ti/Tb native MAE/action support를 initial/고정checkpoint에서 확인한다.
온라인 방문 분포 error와 공통 probe를 혼동하지 않는다. 동일-state 양 행동 정답이 없어
행동 순위 정확도는 NA다. Probe는 fit/normalization/n 선택에 사용하지 않는다.

별도 evaluation-only diagnostics는 첫 fresh seed의 기존 continuous target probe를 재사용한다.
각 episode minute0/10/20/... 중30분 정답이 모두 있는 동일 origin과 factual action sequence로
WM0/Dfinal의 H={1,3,5,10,20,30} teacher-forced vs free-run trajectory/endpoint/reward MAE를
구분한다. Free-run은 자기 예측 상태를 재입력하며 episode 경계를 넘지 않는다.
새 env query0, optimizer0, replay삽입0이다. 실제 planning horizon은1을 유지한다.
이 예측 진단이 긴 planning 정책 대조군을 대신하지 않는다.

## 분석·주장 제한

H1=long D−C, H2=(D−C)long−(D−C)short를 분리한다. B−A, D−B,
coupling=(D−C)−(B−A)를 각응답에 보고하고 long D−E/D−F/D−G를 함께 제시한다.
Grid의 모든 n에 같은 paired contrast를 보존한다. 반복 단위는 학습 seed, raw paired값,
mean/sample SD/complete pair count를 보고한다. P-value/CI는 이번 계약에서 계산하지 않는다.
2/3seed 결과를 확증이나 episode 수 기반 유의성으로 표현하지 않는다.

Fully observed TD1은 유효하다. Thermal lag는 pulse 크기/형태도 바뀌므로 pure dead-time
인과실험이 아니다. Reward에 energy/switch penalty가 없다. Known phase/reward hybrid WM이다.
MAE 개선은 control 개선의 대체 증거가 아니며 긴 model-planning 정책보다1-step 제어가
우수하다는 주장을 하지 않는다. Source→stationary target 이전과 학습 도중 변화 적응을 구분한다.
D−B에는 source 사전정보/추가 계산이 포함된다. DDQN own validation-best와 공통 n*가 다르면
동일-n 비교이며 각자 튜닝한 최적 pipeline 비교가 아니다. Source/탐색 비용도 따로 계상한다.

## 실행·재현·보존

저장소 root에서 기존 paju venv Python을 읽어 사용한다. 예시의 `python`을 해당 절대 경로로 바꾼다.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.thermal_sweep prepare
python -m experiments.thermal_sweep profile --run NEW_RUN
python -m experiments.thermal_sweep worker --run NEW_RUN
python -m experiments.validate_thermal_sweep --tests-only --run NEW_RUN
python -m experiments.validate_thermal_sweep --run NEW_RUN
python -m experiments.thermal_sweep_diagnostics --run NEW_RUN
python -m experiments.thermal_sweep_report --run NEW_RUN
python notebooks/benchmarks/execute_thermal_sweep.py --run NEW_RUN
```

Status/checkpoint/optimizer/replay/RNG/counter를 resume.joblib에 보존하고 완료 cell은 skip한다.
Cap은 worker 합계21,600초이며 profile/source/평가/diagnostics/validator/전체elapsed를 구분한다.
Cap에서 partial을60k로 표시하지 않는다. 부족한 대비는 실제 complete pairs와 not_run을 보고한다.
원본 frozen manifest/amendment/선택SHA, reused source/checkpoint SHA, 새 actual HEAD를 저장한다.

Validator는 실제batch 수식/lineage/수동Adam, 실제WM/L2/frozen/random/G, selection분리,
평가비간섭과 final checkpoint의10episode action SHA/return재현, 보호SHA를 검사한다.
Framework/user notebooks/practice/oldruns를 보존하고 이번 코드/config/tests/docs/output-free
source notebook만 명시적으로 commit한다. Run/raw/checkpoint/cache는 commit하지 않는다.
Push/API/장치/DOCX 작업은0이다.

ELI5 notebook과 standalone HTML은 저장 결과만 읽는다. 새 모델 load/inference/환경step을 하지 않는다.
Paper n-AUC·fresh learning curves·paired effects·long ablation 표/캡션을 PNG/PDF/SVG/CSV/Markdown으로
저장한다. PNG 시각검토, notebook 실행, 외부 script가 없는 HTML 구조 검증 범위를 구분해 보고한다.

## 참고

- Sutton/Barto(2018), Ch7: https://www.incompleteideas.net/book/bookdraft2018mar21.pdf
- Fedus et al.(2020): https://proceedings.mlr.press/v119/fedus20a.html
- Agarwal et al.(2021): https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html

문헌은 설계 참고이며 최적 n이나 성능을 보장하지 않는다. On-policy 보장을 off-policy DDQN에 적용하지 않는다.

## 실제 완료: 2026-10-17

Run: `runs/thermal_sweep/20261017_092316`.
Timing profile의 105-cell 보수적 예상23,211.8초가21,600초 cap을 넘어 본 학습 전에
탐색20261025/26의2seed fallback을 동결했다. 확인20261028/29/30의3seed는 유지했다.
Grid64(cache16+신규48), 확인24, long ablation9: 신규81개를 각각60,000분 완료했다.
기존27개 결과와 원본 manifest는 보존했다. Third exploration seed는 별도 참고표다.

공통 n*=10을11:11:13 KST validation-only로 동결한 뒤 새 target 확인을 시작했다.
전체 n_best / n_plus: short DDQN3/3, short Dyna5/5, long DDQN1/10, long Dyna1/10.
따라서 long validation에서는 n>1이TD1을 이기지 못했다. 동일 n*의 확인이며 각 알고리즘의
개별 최적 pipeline 비교가 아니다.

새 seed paired dense AUC(mean±sample SD, n=3; 양수는 앞 조건이 높음):

| 대비 | 차이 | 양수 seed |
| --- | --- | --- |
| H1 long D−C | −0.139327 ±0.033614 | 0/3 |
| H2 (D−C)long−(D−C)short | −0.113041 ±0.049242 | 0/3 |
| DDQN B−A short | −0.255788 ±0.117618 | 0/3 |
| DDQN B−A long | +0.087280 ±0.106136 | 2/3 |
| D−B short | +0.223008 ±0.126926 | 3/3 |
| D−B long | −0.131277 ±0.108292 | 0/3 |
| Coupling short | +0.229503 ±0.134419 | 3/3 |
| Coupling long | −0.226606 ±0.137350 | 0/3 |
| D−E long | −0.013106 ±0.028450 | 1/3 |
| D−F long | +0.025186 ±0.048629 | 1/3 |
| D−G long | +0.010657 ±0.019585 | 2/3 |

이번 공통 n*·세 seed에서는 긴 응답 Dyna의 n-step 이득과 양의 response interaction을
관측하지 못했다. Ablation 방향도 seed 간 일관되지 않았다. n-step 전체의 무효나
통계적 확증으로 일반화하지 않는다. H1은 coarse AUC−0.032112±0.089206,
early AUC−0.436507±0.133583, final reward−0.002188±0.003790이다.
Dense 지표는 초기 실제 평가의 급락을 반영한다. 이 결과로 주 지표를 바꾸지 않았다.

WM은 실제 factual-only로 적응했지만 제어 AUC 개선과 동의어는 아니었다. 첫 새 seed의
long D 최종 WM에서 H30 Ti teacher-forced trajectory MAE0.001296°C,
free-run trajectory MAE0.008575°C/endpoint0.013471°C였다. 같은90origin/action을 사용했고
새 환경 query0, fit0이다. 실제 Dyna planning은 독립1-step으로 유지했다.

Worker10,680.54초(cap21,600, profile포함), 신규target4,860,000/source120,000/probe6,000,
Q Adam1,204,713/온라인WM583,791/sourcepretrain18,000/imagined39,978,624행이다.
평가·validation·profile·validator·fixture query 및 과거 재사용 비용은 ledger에 분리했다.
처음 HTML 생성 전에 보고서 집계의 후보n/표본수n 충돌을 수정하고 회귀를 추가했다.
Grid summary의 표본수 열은 `paired_seeds`, 후보 길이는 `n`으로 유지한다.

검증: 관련166passed/22skipped. 전체 저장소 회귀는2526passed/229skipped/10failed였다.
10개는 기존 notebook/subprocess import7, MC truncation1, NumPy bool변환2이며 후자3개는
신규 파일이 없는 기준HEAD archive에서도 재현했다. Core/example119개 SHA 변경0이다.
실제 validator97/97pass: 실제 target·lineage·수동gradient/Adam·WM·selector·최종10episode
checkpoint action/return재현. 보호1429개 SHA 변경0. 추가7개 실제 resume snapshot을
round-trip하여 optimizer parameter identity/replay/RNG/counter를 검사했다. 이는 snapshot
검증이며 전체 worker CLI의 강제중단→재개 통합시험을 실행했다는 뜻은 아니다.

`report.md`, `selection_frozen.json`, `confirmation_paired_seed.csv`,
`confirmation_paired_summary.csv`, `actual_horizon_histograms.csv`,
`query_compute_ledger.json`, `validation.json`, `delivery_validation.json`을 함께 읽는다.
ELI5는 `notebook/thermal_sweep_eli5.html` 및 실행된ipynb, 논문용PNG/PDF/SVG/표/캡션은
`paper/`다. Actual PNG6개를 시각 검수하고 HTML은 notebook실행·구조를 검사했다.
전체 HTML의 브라우저 screenshot 검수는 수행하지 않았다. Source notebook은 output-free다.
