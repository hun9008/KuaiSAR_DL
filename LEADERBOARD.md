# KuaiSAR CTR Baseline Leaderboard

현재 여섯 baseline(`Wide & Deep`, `DeepFM`, `DCNv2`, `DIN`, `DIEN`,
`HyFormer`) 구현을 기준으로 집계한다. 모든 수치는 validation AUC로 선택한 best
checkpoint의 test 결과이며, AUC는 높을수록, LogLoss는 낮을수록 좋다.

## 결과 포함 기준

- 기준 구현 commit: `13d484c`
- seed: 42
- split: global event-time 80/10/10
- validation/test: 원본 분포
- primary metric: Test AUC
- source: `runs/{model}__{task}__{regime}__seed42/metrics.json`
- 2026-12-02 이후 현재 구현으로 실행한 결과만 포함

2026-12-02 이전에 생성된 결과와 과거 `search_end_30m` 결과는 현재 baseline
구성 및 END30 정의가 다르므로 제외한다. 해당 과거 `metrics.json`이 `runs/`에
남아 있더라도 현재 결과로 간주하지 않는다.

## Member 2: Search

Test rows는 모든 run에서 1,460,572개다.

### Original

| 순위 | Model | Valid AUC | Test AUC | Test LogLoss | Epochs | Time (s) |
|---:|---|---:|---:|---:|---:|---:|
| **1** | **DCNv2** | **0.861763** | **0.854688** | 0.021280 | 4 | 150.805 |
| 2 | Wide & Deep | 0.857076 | 0.850070 | **0.021280** | 4 | 714.182 |
| 3 | DeepFM | 0.855560 | 0.848689 | 0.021315 | 4 | 181.444 |

Wide & Deep의 LogLoss 원값은 `0.0212799758`, DCNv2는 `0.0212802179`로,
소수점 여섯 자리 표에서는 같지만 Wide & Deep이 근소하게 낮다.

### Sampled 1:10

| 순위 | Model | Valid AUC | Test AUC | Test LogLoss | Epochs | Time (s) |
|---:|---|---:|---:|---:|---:|---:|
| **1** | **DCNv2** | **0.857416** | **0.849609** | 0.089732 | 4 | 14.698 |
| 2 | Wide & Deep | 0.855483 | 0.846415 | **0.089689** | 4 | 67.602 |
| 3 | DeepFM | 0.853841 | 0.844586 | 0.090538 | 4 | 17.017 |

## Sampling 영향

`sampled_1_10 Test AUC - original Test AUC`이며 음수는 sampling 후 성능
하락을 뜻한다.

| Model | Search Test AUC Δ | Original 대비 학습 시간 |
|---|---:|---:|
| Wide & Deep | **-0.003655** | 9.5% |
| DeepFM | -0.004103 | 9.4% |
| DCNv2 | -0.005079 | 9.7% |

세 모델 모두 sampled 학습에서 AUC가 소폭 하락했고 LogLoss는 크게 증가했다.
이는 sampled train 분포에서 학습한 확률을 원본 validation/test 분포에 별도
calibration 없이 평가한 결과다. AUC 기준 최고 모델은 두 regime 모두 DCNv2다.

## END30

현재 정의의 `end_30m`에 대해 여섯 모델 모두 아직 유효한 최신 결과가 없다.

| 구분 | Model | 상태 |
|---|---|---|
| Non-seq | Wide & Deep | 미실행 |
| Non-seq | DeepFM | 미실행 |
| Non-seq | DCNv2 | 미실행 |
| Seq | DIN | 미실행 |
| Seq | DIEN | 미실행 |
| Seq | HyFormer | 미실행 |

END30은 동일한 prediction row와 original split에서 non-seq 세 모델과 seq 세
모델을 비교한다. 결과가 생성되면 이 절에 Valid AUC, Test AUC, Test LogLoss,
epoch 및 실행 시간을 추가한다.

## 최종 보고 전 남은 항목

- 현재 `end_30m` 정의로 여섯 baseline 실행
- Like, Follow, Share 담당자의 최신 결과 병합
- seed 43, 44 추가 실행 후 3-seed 평균과 표준편차 보고
- sampled 결과의 probability calibration 또는 prior correction 적용 여부 명시

