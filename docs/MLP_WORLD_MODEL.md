# MLP World Model과 Neural Dyna-DQN

`W.MLP`는 연속 **벡터 관측·이산 행동**의 1-step 동역학을 학습한다.
Policy/Value 추론용 Model과 별도 `nn.Module`이며 기존 `W.Tabular`, `P.Dyna`, `L.DQN`을 변경하지 않는다.
생성자·출력·reset·checkpoint 계약은 [API](API.md#continuous-observation-mlp-world-model)에 있다.

## 실행

```bash
python -m examples.cartpole_dyna_dqn --seeds 7 11 19 \
  --steps 10000 --model-episodes 200 --model-epochs 40 \
  --output /tmp/cartpole_mlp.json --plot /tmp/cartpole_mlp.png
```

Plot에는 notebooks extra의 Matplotlib이 필요하다. 기본 라이브러리와 JSON 출력에는 필요하지 않다.
짧은 실행 검사는 `--model-episodes 10 --model-epochs 3 --steps 24 --batch-size 4
--warmup-steps 8 --planning-start 12 --max-steps 8 --eval-episodes 1`로 실행할 수 있다.
성능 비교는 짧은 Smoke Test와 구분한다.

## 예측 정확도 검사

- CartPole-v1, CPU float32, Shared MLP `(128,128)`, ReLU, Adam `lr=.001`.
- Seed마다 별도 Random Behavior로 200개의 완료 Episode를 수집한다. 실제 마지막 관측과
  자연 종료·TimeLimit flag를 보존한다. Simulator의 내부 state/equation을 감독 label로 사용하지 않는다.
- 전체 Episode를 시간순 60/20/20%로 분리한다. 같은 Episode의 인접 전이가 서로 다른 Split에
  들어가는 누수를 피한다. 모든 Split이 같은 환경과 Behavior 분포를 사용하므로 분포 밖 검증은 아니다.
- Train Replay만 샘플링한다. Batch 128, 40 Epoch, Epoch당 `max(1, floor(train_rows/128))` 갱신.
  초기 State Delta/Reward/Termination loss 가중치는 모두 1이다. 정규화·class balancing은 없다.
- Validation의 Delta MSE + Reward MSE + Termination BCE로 checkpoint를 고른다.
  Test label은 선택에 사용하지 않고 최종 예측 오차만 한 번 계산한다.
- Delta/Reward는 원래 물리 단위의 전체 원소 MAE/RMSE다. Termination은 자연 종료 label에 대한
  **확률** MAE/RMSE와 BCE다. 불균형한 label의 단순 Classification Accuracy로 대체하지 않는다.

환경: macOS 15.8.1 Intel, Python 3.12.15, PyTorch 2.13.0, NumPy 2.5.3, Gymnasium 1.4.0.

|Seed|Train / Validation / Test 전이 수|선택 Epoch|Delta RMSE|Reward RMSE|Termination probability RMSE|Termination BCE|
|---|---|---|---|---|---|---|
|7|2667 / 877 / 866|37|0.010453|0.015088|0.143403|0.072033|
|11|2636 / 868 / 988|40|0.007381|0.014081|0.127983|0.056326|
|19|2603 / 915 / 778|40|0.008669|0.015964|0.152913|0.080108|

각 Seed의 Audit 학습은 800회 갱신이다. Test의 자연 종료 비율은 Seed 7: 4.62%, Seed 11: 4.05%, Seed 19: 5.14%다.

|Seed|Delta MAE|Reward MAE|Termination probability MAE|
|---|---|---|---|
|7|0.005507|0.007448|0.049115|
|11|0.004882|0.006173|0.039244|
|19|0.005384|0.009621|0.048177|

예측 검사용 모델·데이터는 아래 제어 실험의 초기 World나 Replay에 전달하지 않는다.
이 오차를 Online Dyna World의 동일한 정확도나 긴 가상 Rollout의 정확도로 해석하지 않는다.

## Real DQN / Dyna-DQN 비교

두 실행은 같은 Q 초기화 Seed·환경 Step 예산·Hyperparameter를 사용한다. 각각 독립적인 실제
환경 경험을 수집한다. Planning으로 Q가 바뀌면 이후 행동과 Episode도 달라지므로 동일 경험은 아니다.
두 실행 모두 기본 DQN이며 Double DQN, Reward Shaping, Gradient Clipping을 추가하지 않는다.

- Q: `R.MLP(4,(128,128)) + E.DiscreteQ(128,2)`, Adam `lr=.0005`, `gamma=.99`, SmoothL1.
- 실제 Replay 10,000, Batch 64, Warm-up 1,000 Step. 이후 환경 Step당 Real Q Update 한 번.
- Epsilon `1 -> .05`를 10,000 Step에 걸쳐 선형 감소. Target hard sync는 환경 250 Step마다.
- Dyna는 별도 초기화·Optimizer의 `W.MLP(4,2)`를 사용한다. 실제 전이만 `observe`한다.
  매 Real Q Update와 같은 실제 Batch로 World를 한 번 학습한다. 추가 Replay RNG를 소비하지 않는다.
- 2,000 Step부터 `P.Dyna(world, same_learner, batch_size=64).plan(1)`을 호출한다.
  64개의 관측 시작 pair에서 독립적인 1-step 가상 전이를 만들고 **동일 L.DQN과 Q Optimizer**로
  한 번 더 갱신한다. 가상 데이터로 World를 재학습하지 않는다.
- 초기·최종 Greedy 평가는 별도 환경에서 동일한 10개 Reset Seed로 수행한다. 환경당 최대 500 Step.
  예산 끝의 열린 Episode는 완료 Episode 통계에 포함하지 않고 길이를 별도로 기록한다.

|Seed|초기 Greedy 평균 Reward|DQN 최종|Dyna-DQN 최종|완료 Episode (DQN / Dyna)|
|---|---|---|---|---|
|7|9.5|99.5|135.9|228 / 232|
|11|9.7|165.4|147.2|185 / 219|
|19|28.1|168.7|147.5|196 / 241|

각 실행의 실제 환경 Step은 10,000, Real Q Update는 9,001, Target Sync는 40회다.
DQN의 추가 Planning/World Update는 0회, Dyna의 Planning Q Update는 8,001회,
World Update는 9,001회다. 별도 예측 Audit 수집·평가 비용은 이 제어 Step 예산에 포함하지 않는다.

최종 Seed 평균 ± population 표준편차: DQN **144.53 ± 31.87**, Dyna-DQN **143.53 ± 5.40**.
Seed 7에서는 Dyna의 평가가 높았고 Seed 11·19에서는 DQN이 높았다.

![CartPole real environment steps and total Q updates](assets/cartpole_mlp_world.png)

같은 환경 Step에서도 Dyna는 추가 Q Update와 World Training을 사용한다. 환경 Step 곡선만으로
샘플 효율·계산 효율 우위를 주장하지 않는다. 그래프 오른쪽은 총 Q Optimizer Update를 별도로 표시하며
World Update 비용과 모델 오류도 함께 고려해야 한다. 제한된 Seed·예산의 수치는 알고리즘 우열의 증명이 아니다.

## 저장과 남은 범위

World checkpoint는 가중치뿐 아니라 생성자 설정·성공 학습 수·순서 있는 관측 Pool도 포함한다.
World Optimizer와 Online/Target Q·Q Optimizer·Replay/Planner/행동/환경 RNG는 별도로 저장한다.
검증 테스트는 World와 Optimizer를 복원한 다음 예측·가상 표본·다음 학습 결과의 일치를 확인한다.
`reset()`은 가중치를 유지하고 Pool과 학습 준비 상태를 비운다. 새 무작위 모델은 새 인스턴스로 만든다.

현재는 1-step MLP의 Point Prediction이다. Truncation 예측, 자동 정규화, Ensemble, Uncertainty,
Model Trust, Prioritized Replay, Multi-step Rollout, 연속 행동을 지원하지 않는다.
종료를 확률적으로 샘플링하지만 관측 동역학과 보상의 확률분포를 모델링하지는 않는다.
`is_trained`는 성공한 학습 호출 여부이며 Planning 품질 보장이 아니다.
기존 범용 Planner는 가상 Batch를 단일 `sample(rng)` 호출들로 구성하므로 CUDA에서는 각 호출의
CPU 전송·동기화 비용이 있다. Vectorized Planning 최적화는 이번 범위에 포함하지 않았다.

## 검증 결과

- 전체 pytest: **2,505 passed / 229 skipped** (4,437.22초).
  Notebook 27개를 각각 Run All 두 번 실행하고 텍스트·그래프 재현성을 검사했다.
  Gymnasium 22개는 정밀 수치와 RNG 상태도 비교했다.
- Notebook 제외 계약·통합·설치 테스트: **2,478 passed / 229 skipped**.
  로컬 미추적 실험 테스트 7개도 포함된 수치다. 병행 작업으로 바뀐 최신 실험 테스트는 별도로
  재실행하여 **7 passed**를 확인했으며 이번 Commit에는 포함하지 않는다.
  해당 로컬 테스트의 joblib/pandas는 임시 경로에서만 제공했으며 패키지 의존성은 바꾸지 않았다.
- 정확한 One-hot/Delta/Reward/Termination 계산, 세 Loss 감소, dtype/device 변환,
  Input Gradient, Ring 소유권·Capacity·Sampling RNG, 실패한 학습의 준비 상태,
  World/Optimizer checkpoint 재개와 기존 Tabular Planning/RNG 회귀를 검증했다.
- CPU float32/float64를 실행했다. CUDA가 없는 Mac이므로 CUDA는 미실행이며,
  동일 테스트의 CUDA 분기는 사용 가능한 환경에서 실행된다.
- Wheel/sdist를 각각 임시 가상환경에 설치하고 checkout/examples 없이 W.MLP와
  Dyna/DQN 및 기존 알고리즘 Smoke Test를 통과했다.
- Quickstart, FrozenLake Q-learning, 기존 CartPole DQN·Gridworld DP/MC/TD Smoke Test와
  신규 CartPole 3-Seed 전체 비교를 실행했다. 확률적 성능을 pytest 합격 조건으로 사용하지 않는다.
- README SVG는 기능·통합·설치 및 실제 환경 검증 후 Tabular/MLP 표기만 추가했다.
  기존 연결·배치를 유지하고 XML/렌더링 및 Script/외부 리소스 부재를 확인했다.
