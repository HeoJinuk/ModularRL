# MountainCar pretrained/adaptive n-step DDQN-Dyna benchmark

실험 adapter만 추가하며 core/PPO 및 기존 notebook/관수 결과를 변경하지 않는다.
기준 저장소 HEAD는 `0b97e45`다. 요청에 언급된 세 MountainCar/CartPole Dyna
reference script와 MLPWorldModel/DynaLearner는 현재 checkout에 없었다.
현재 Model/DoubleDQNLearner, TD0/NStepTargetGenerator, TDLossUpdateRule과
TransitionBatch/SequenceBatch를 재사용한다. Replay는 그 계약을 만족하는
실험 전용 vectorized 실제 trajectory ring이며 core의 buffer를 교체하지 않는다.
현재 MLPRepresentation의 기본 activation ReLU를 Q에 유지한다.
실행 도중 병행 commit `8906c37`이 framework MLPWorldModel을 추가했다. 이를
보존하고 본 실험의 동결 adapter는 교체하지 않았다. 기존 batch class/DDQN/Model/
target 구현은 그대로이며, 세 공개 export 파일의 추가만 해당 commit과 대조한다.

## 사전 고정

설정은 `mountaincar_adaptive_config.json`, 각 run의 `config_proposed.json` /
`config.json` / `manifest_frozen.json`과 SHA에 남긴다. source 및 B probe는
Gymnasium에서 수집한 simulator transition이며 실측 현장 데이터가 아니다.

- Gymnasium1.2.3 MountainCar-v0, force.001, gravity A.0025 / B.00275,
  관측2D/행동3개/보상-1/원래 goal/TimeLimit200, action repeat·지연·queue없음.
- Seed20261022/23/24. A source40000개와 별도 B probe2000개/seed.
  random/momentum 정책을 episode별로 교대하고 episode%5=4를 validation으로
  분리한다. 마지막 불완전 source episode도 한 partition에만 속한다.
- WM64×64 Tanh, input normalized state+action one-hot, output standardized
  native2D delta. source train 입력/delta transform을 고정한다. Adam.001,
  batch128,3000update,250마다 source validation으로만 checkpoint선택.
  B probe/주요평가로 선택하지 않는다. 이때 Q update/replay삽입0.
- DDQN Q256×256 ReLU, 입력 정규화없음, Adam.004/eps1e-5,
  SmoothL1,clip norm10,gamma.98,batch128,capacity10000.
  learning starts1000,16interaction마다8sub-update,600마다target hard sync.
  epsilon1→.07을 처음20% 동안 선형 감소. real n=1 또는3 고정.
- 각 sub-update는 같은 Q/target에서 real+beta1×planning(K1) gradient를
  합산한 뒤 clipping/Adam을 한 번만 한다. WM optimizer는 별도다.
- C/D/F WM은 실제 replay128개 이후4interaction마다 gradient1회.
  planning은 실제 replay origin/action128개를 독립1-step 예측한다.
  model next를 origin으로 되먹이지 않는다. planning env query0.
- 알려진 task reward/goal과 상태 bounds clipping만 사용한 hybrid WM이다.
  raw비유한 예측은 실패이며 finite raw bounds 위반/벽 보정 건수를 기록한다.
- E는 D의 A종료 snapshot을 복원해 B 첫 전이 전부터 WM만 동결한다.
  Q/target/Adam/replay/env/RNG/counter를 복원하며 공유 A비용을 중복 세지 않는다.
  F는 같은 source transform을 쓰므로 무사전정보 대조군이 아니다.
- Real n3은 uncorrected off-policy reward return이다. true terminal만 bootstrap을
  끄고 TimeLimit의 실제 final observation은 bootstrap하되 reset과 연결하지 않는다.
  phase변경은 trajectory terminal이 아니며 과거 A labels를 B로 덮어쓰지 않는다.

## 실행 예산과 프로토콜

실제4000-step baseline/Dyna profile(각188 Q event/1504 Adam), fixture와 actual
QA가 먼저 통과했다. warmup이후 속도로만 산정한120000-step 예상8993.169초가
주요 worker 상한14400초 이내여서 기본120000을 유지했다. shift=60000이다.
120000→80000 축소 규칙은 설정/코드에 있지만 이번 실행에서는 적용하지 않았다.
조건별 예산 변경/좋은 seed 선택/성공할 때까지 자동 재학습은 없다.

A DDQN1, B DDQN3, C pretrained/adaptive Dyna1, D pretrained/adaptive Dyna3,
E D의 shift분기 WMfreeze, F random/adaptive Dyna3, G DDQN3+추가realTD1을
seed별로 모두 완료한 뒤 다음 seed로 진행한다. 주요 worker는 CPU2로 순차 실행한다.
중간 resume에는 optimizer/RNG/환경/replay를 보존한다. worker receipt가 남은
비용을 누적하므로 resume로 예산을 초기화하지 않는다. 비정상 중단의 active receipt는
자동 무시하지 않고 먼저 비용을 확정해야 한다.

평가는 별도환경/공통10개 reset seed/epsilon0/no-grad이며 train fingerprint
불변을 검사한다. A의0/25%/shift직전, 같은 Q의 B0, B예산0~100% 고정10%간격을
평가한다. sourceBprobe나 주요평가로 모델/설정을 고르지 않는다. 마지막checkpoint가
최종이다. goal은 실제 terminated로 판정한다. B AUC는 사전 고정한지점의 trapezoid를
B예산으로 나눈 값이며 seed3개가 반복실험 단위다. 평가episode30개를 독립학습30회로
합쳐 유의성을 주장하지 않는다. B0와 회복량을 함께 보고한다.

## 파일과 재현

현재 실행은 `runs/mountaincar_adaptive/20261016_200713`이다. 생성결과는 Git에서
ignored되는 `/runs/` 아래에만 저장한다. source/probe NPZ, episode split, frozen
config/manifest, pretrained/online/Q checkpoint와 optimizer/RNG/replay resume,
seed별 evaluation/WM/compute/query ledger, `report.md`, 5개 그림과 출력전용
notebook HTML을 보존한다. 소스 notebook은 출력이 없고 새 추론/학습을 하지 않는다.

기존 Python:
`/Users/labuser/Documents/ChatGPT/논문연구/paju/preprocessing/irrigation_qc/.venv/bin/python`.
이 venv를 읽어 사용하며 paju 코드/입력/기존 run은 쓰지 않는다.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.mountaincar_adaptive --prepare-only
python -m experiments.mountaincar_adaptive --profile-only --run NEW_RUN
python -m experiments.validate_mountaincar_adaptive --smoke-only --run NEW_RUN
python -m experiments.mountaincar_adaptive --worker-only --run NEW_RUN
python -m experiments.validate_mountaincar_adaptive --run runs/mountaincar_adaptive/20261016_200713
python -m experiments.mountaincar_adaptive_report --run runs/mountaincar_adaptive/20261016_200713
python notebooks/benchmarks/execute_mountaincar_adaptive.py --run runs/mountaincar_adaptive/20261016_200713
python -m experiments.validate_mountaincar_adaptive --tests-only --run runs/mountaincar_adaptive/20261016_200713
```

fixture와 실제-run validator를 구분한다. dynamics/reset, replay·n-step 경계,
DDQN target, 합산gradient/단일Adam, source checkpoint/transform, adaptive WM
실제 gradient/tensor 변화, E분기/불변, 실제원점 planning/무환경조회,
평가비간섭과최종reload를대조한다. 완료 결과와 비용은 run report가 기준이다.
코드/설정/테스트/문서/출력없는notebook만 명시적으로 stage하고 commit한다.
checkpoint/raw/출력/cache/사용자 notebook 수정은 commit하지 않는다. push/API/장치0.

## 실행 후 CLI 정리

실제 matrix는 prepare/profile/smoke/worker를 별도 명령으로 실행했다. 완주 후
단독 CLI의 smoke 호출 누락을 수정하고 과거 참조 파일 부재 metadata를 설계 commit
0b97e45 기준으로 명확히 했다. 학습·데이터·평가 함수와 고정 설정은 byte-identical이며
validator가 동결 소스와 이 두 변경만 정확히 대조한다. 기존 결과는 재학습하지 않았다.

## 완료 결과

`20261016_200713`은 3 seed × 7 조건을 모두120000 interaction 기준으로 완료했다.
complete21, failed0, partial0, 미실행0이다. E는 D의 A prefix를 공유한다.
실제 주요 worker 합계는9880.301초로14400초 상한 이내였다. source120000개,
새 target2340000개, B probe6000개이며, 평가/profile/fixture/validator를 포함한
측정 환경 query 합계는2885266회다. planning 환경 query/imagined chain은0이다.

D의 B normalized return AUC는 -110.275±2.703(seed SD)다. 사전 정의 비교의
paired AUC 차이 D-C/D-B/D-E/D-F/D-G 평균은 각각 +40.633/+4.667/+4.922/
+9.200/+10.922이며 각 비교에서3 seed 모두 양수였다. 이 고정 설정에서 적응곡선의
이점을 지지하지만 seed3개로 통계적 일반성을 확정하지 않는다. 마지막 return은
D=-111.567, F=-106.867, G=-107.033이며 goal 성공률은96.67%/100%/100%다.
최종 성능의 일관된 D 우위는 지지되지 않았다. D-E 최종 차이도 seed별로 혼합이다.
source 사전정보와 추가 계산 비용을 제외한 순수 sample complexity 감소나 관수
현장 성능, 물리적10분 지연 해결의 증거로 해석하지 않는다.

관련 pytest160 passed/25 skipped(CUDA unavailable), 실제 validator21/21 pass다.
fixture와 실제 checkpoint/target/Adam/WM/E분기 검증을 구분했다. shared venv의
외부 tests namespace 충돌은 실행기에서 해결했고 최초 collection 오류도 run에 보존했다.
저장 결과만 읽는 notebook은6 code cell/5 embedded figure, 오류0, 학습/새 추론/
환경 step0이며 HTML은 외부 script 없이 생성했다. 그림5개는 직접 시각 확인했다.
전체 HTML의 browser screenshot은 로컬 file URL 정책으로 확인하지 않았으며,
실행 notebook·HTML 구조 검사와 저장 PNG 시각 확인 결과를 구분해 기록했다.

완전한 결과와 seed별 차이/WM 원단위 오차/비용은 아래 산출물이 기준이다.

- `runs/mountaincar_adaptive/20261016_200713/report.md`
- `runs/mountaincar_adaptive/20261016_200713/notebook/mountaincar_adaptive_eli5.html`
- `runs/mountaincar_adaptive/20261016_200713/validation.json`
- `runs/mountaincar_adaptive/20261016_200713/query_compute_ledger.json`

사용자의 기존15개 수정 notebook과 untracked practice 자료, 병행 commit8906c37을
보존했다. 새 결과/모델/데이터/cache와 기존 사용자 변경은 이번 commit에 포함하지 않는다.
