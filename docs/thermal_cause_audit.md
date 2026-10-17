# Thermal 초기 action-gap 감사

기존 `thermal_planning`과 연결된 `thermal_sweep` 산출물만 사용한다. 실험 runner나 framework를 수정하지 않으며 새 source 수집, WM fit, 정책 trajectory 학습을 수행하지 않는다. CPU2 threads, 기존 runtime을 사용한다.

## 실행

저장소 루트에서 기존 Python 환경으로 실행한다. `NEW_KST_TIMESTAMP`는 아직 없는 새 폴더여야 한다.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.thermal_cause_audit --out runs/thermal_cause_audit/NEW_KST_TIMESTAMP
python -m experiments.thermal_cause_audit_terms --run runs/thermal_cause_audit/NEW_KST_TIMESTAMP
python -m experiments.validate_thermal_cause_audit --run runs/thermal_cause_audit/NEW_KST_TIMESTAMP
python -m experiments.thermal_cause_audit_report --run runs/thermal_cause_audit/NEW_KST_TIMESTAMP
python notebooks/benchmarks/execute_thermal_cause_audit.py --run runs/thermal_cause_audit/NEW_KST_TIMESTAMP
python -m experiments.validate_thermal_cause_audit --run runs/thermal_cause_audit/NEW_KST_TIMESTAMP
python -m pytest tests/test_thermal_cause_audit.py
```

첫 명령은 최초512분과1000/2000/4000/6000/10000분의 실제 pre-update snapshot을 사용한다. 실제 Q·target·WM·Adam 상태와 실제 표본을 읽고, 각 branch를 같은 원본에서 한 번만 update한다. Missing trace를 복원하려고 중간 학습을 다시 실행하지 않는다. 전체144snapshot의 최대768clone Adam은 신규 정책 학습과 분리한다. Oracle diagnostic step 상한200000, clone Adam1000, worker1200초이며 partial/failed 상태를 ledger에 남긴다. 같은 감사를 재실행하면 진단 비용이 다시 발생한다.

`thermal_cause_audit_terms`는 F branch의 per-row oracle target/TD를 공개하기 위해 동일한 기록 행동열을 재계산한다. 추가 backward/Adam은0이며 반복 query와 시간이 같은 누적 ledger 상한에 포함된다. 이미 상세표가 있으면 재실행하지 않는다.

## 해석 계약

- Actual A는 별도로 계산한 SmoothL1 gradient·합산 clip·기존 Adam을 통해 저장된 post-Q/optimizer와 일치해야 한다.
- B/C는 기존 moment를 유지하므로 과거 planning 영향을 제거한 학습 전체 반사실이 아니다.
- D는 real10의 origin을 고정한 factualTD1 교체, E는 planning10 origin을 고정한 modelTD1 교체다.
- F는 전체 실제 planning batch의 동일 행동열을 oracle에 open-loop 재생한 target 교체다. Oracle 상태에서 새 greedy 행동을 고르는 closed-loop 비교와 다르다.
- Common-origin target은 실제 real batch의 완전한 factual future가 있는 origin을 action별 오름차순 최대8개 사용한다. 과거 독립 planning batch와 같은 표본이라고 해석하지 않는다.
- `model`, `feedback`, `behavior`는10분 target의 세 성분이고, `one_model`, `horizon`, `behavior`는1분 model vs10분 factual 분해다. `horizon` 열은 target의 horizon 성분이다. 원래 rollout 길이는 `oracle_factual_validation.horizon` 및 enriched table의 `actual_horizon`을 본다.
- Native float64 환경 내부 상태는 저장되지 않았다. Oracle는 저장 float32 state로 복원하며 factual state/reward의6e−6 허용오차를 먼저 검증한다. Y는 같은 부정확한 Q를 bootstrap하므로 최적 Q*가 아니다.
- 공통32raw probe/response는 결과 계산 전에 source-train·기존 target-probe·factual 상태에서 결정적으로 고른다. Probe나 clone을 독립 seed로 세지 않는다.
- `report.md`, `hypothesis_evidence.csv`, seed별 표에서 관측·국소 개입·약화된 가설·미확인을 구분한다. 단일-step 개입은 전체 정책 쏠림의 충분 원인을 확정하지 않는다.

## 결과와 보존

`runs/` 아래 inventory, lineage, target 분해, oracle factual 검증, clone/probe 결과, 비간섭·query ledger, 보고서, 네 그림, 독립 offline HTML, 실행 notebook은 Git에서 제외된다. Source notebook은 output-free다. Renderer와 notebook은 저장 표·이미지만 읽으며 모델 load/추론/optimizer/oracle가 없다.

관련 단위 테스트와 actual saved-evidence validator를 실행한다. 기존 테스트 중 실제800분 trajectory를 다시 학습하는 smoke는 이번의 신규 trajectory0 제한 때문에 실행하지 않는다. 전체 회귀의 기존 notebook/import 실패는 사용자가 지정한 감사 범위에서 반복하거나 수정하지 않는다. 사용자 notebook15개와 `notebooks/practice/`, 기존 source/run/checkpoint를 보존하고 새 소스·테스트·문서·output-free notebook만 명시적으로 stage한다. Push하지 않는다.
