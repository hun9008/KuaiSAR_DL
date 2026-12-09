# MEDA 실험: DCNv2, Like (Member 1)

매 epoch 시작 시 임베딩을 다시 초기화하는 MEDA([arXiv 2407.01607](https://arxiv.org/abs/2407.01607))가
KuaiSAR에서 one-epoch overfitting을 막는지 확인한 실험이다. seed 42 한 번만 돌렸다.

## 설정

- 모델과 task: DCNv2, Like. 조건은 `original`과 `sampled_1_10` 두 가지다.
- 하이퍼파라미터: lr 1e-3, weight decay 1e-6, batch 4096, embedding 32, hidden [256, 128].
- 학습: 10 epoch를 모두 학습했다(`patience 10`). 평가는 검증 AUC가 가장 높은 checkpoint로 했다.
- 설정 파일: [`configs/meda_dcnv2_like_shuf.json`](../../configs/meda_dcnv2_like_shuf.json)
- 코드: `reset_embeddings_each_epoch: true`이면 2번째 epoch부터 매 epoch 시작 시 아래 작업을 한다.
  - 모든 `nn.Embedding` 가중치를 xavier uniform으로 다시 초기화한다. padding 행은 0으로 둔다.
  - 해당 임베딩의 AdamW 상태(moment)를 비운다.
  - 구현은 `src/kuaisar_xtr/trainer.py`의 `_reset_embeddings`다. 기본값은 `false`라서 기존 실험에는 영향이 없다.
- 데이터: `data/processed_shuf`를 썼다.
  - `original/train.parquet`와 `sampled_1_10/like/train.parquet`의 전체 행을 한 번 무작위로 섞어서 같은 row group 크기로 다시 저장한 파일이다.
  - 검증셋, 평가셋, `events/`, `manifest.json`은 `data/processed`를 그대로 링크했다.
  - 기본 로더는 row group 순서와 group 안의 행 순서만 섞는다. 기본 학습 파일은 row group마다 `item_id` 구간이 좁아서 3, 5 epoch에 검증 AUC가 크게 떨어진다. 이 영향을 빼기 위해 섞은 파일을 썼다.

## 결과

비교 대상(Standard)은 같은 섞은 데이터와 같은 설정에서 MEDA만 끈 run이다.

| 조건 | 방법 | 최고 Valid AUC (epoch) | Test AUC | Test LogLoss |
|---|---|---|---|---|
| original | Standard | 0.8974 (1) | 0.8967 | 0.0940 |
| original | **MEDA** | **0.8997 (9)** | 0.8967 | 0.0946 |
| sampled_1_10 | Standard | 0.8957 (1) | 0.8945 | 0.1235 |
| sampled_1_10 | **MEDA** | **0.8987 (8)** | **0.8967** | 0.1195 |

epoch별 검증 AUC는 다음과 같다.

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| original, Standard | 0.8974 | 0.8737 | 0.8553 | 0.8398 | 0.8405 | 0.8246 | 0.8322 | 0.8293 | 0.8216 | 0.8283 |
| original, MEDA | 0.8974 | 0.8965 | 0.8983 | 0.8979 | 0.8987 | 0.8991 | 0.8992 | 0.8992 | 0.8997 | 0.8994 |
| sampled, Standard | 0.8957 | 0.8728 | 0.8515 | 0.8568 | 0.8434 | 0.8423 | 0.8432 | 0.8472 | 0.8397 | 0.8464 |
| sampled, MEDA | 0.8956 | 0.8968 | 0.8969 | 0.8978 | 0.8972 | 0.8983 | 0.8976 | 0.8987 | 0.8972 | 0.8980 |

![MEDA vs standard training](meda_dcnv2_like.png)

## 정리

- Standard는 두 조건 모두 1 epoch 뒤 검증 AUC가 0.82–0.85까지 떨어진다(one-epoch overfitting).
- MEDA는 2 epoch 이후에도 떨어지지 않고 천천히 오른다. 최고점은 8–9 epoch에서 나온다.
- 하지만 test AUC 이득은 작다. `original`은 차이가 없고(0.8967 vs 0.8967), `sampled_1_10`은 +0.0022다.
- 즉 MEDA는 2 epoch 이후의 성능 하락은 막지만, 1 epoch 모델보다 크게 좋아지지는 않는다.
  이 벤치마크에서는 1 epoch 학습과 early stopping으로 충분하다.
- seed 1개, 모델 1개, task 1개 결과라서 논문 본문에는 넣지 않았다.

## 파일

- `dcnv2__like__{original,sampled_1_10}__seed42/`: `config.json`, `history.json`(epoch별 train loss, valid AUC, valid LogLoss), `metrics.json`
- `meda_dcnv2_like.png`: 위 그래프
