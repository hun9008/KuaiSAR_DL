# Baseline 정의 및 현 구현

이 문서는 현재 repository에 포함된 여섯 CTR baseline의 **실험 입력, 모델
정의, loss, KuaiSAR 적용 방식**을 고정한다. 논문의 일반적인 설명과 실제
코드가 다를 때에는 실제 코드를 기준으로 적고, adaptation은 별도로 표시한다.

## 1. 공통 예측 문제

모든 모델은 한 prediction row에 대해 binary logit을 출력한다. 학습 loss는
기본적으로 `BCEWithLogitsLoss`이며 평가는 AUC와 log loss를 사용한다.

- action task: `like`, `search`, `follow`, Share(`forward`)의 현재 노출 반응 예측
- END task: 정의된 action 뒤 30분 이내 다음 activity 존재 여부에 따른
  `end_30m` 예측
- split과 label 정의는 모델과 무관하며 동일한 processed parquet을 사용한다.
- 현재 row의 `playing_time`, `duration_ms`와 같은 사후 행동 정보는 정적 입력에서
  제외한다.

## 2. 공통 feature schema

### 2.1 정적 categorical feature

Non-sequential 모델 세 개는 아래 12개 필드를 동일하게 입력받는다.

| 구분 | 필드 |
|---|---|
| ID | `user_id`, `item_id` |
| user/profile | `onehot_feat1`, `onehot_feat2`, `search_active_level`, `rec_active_level` |
| item | `first_level_category_name_en`, `second_level_category_name_en`, `item_type`, `upload_type` |
| time | `event_hour`, `event_dow` |

모든 필드는 preprocessing에서 0을 padding/unknown으로 예약한 정수 ID다.
`event_hour`와 `event_dow`는 `event_time`에서 파생한다. 모델별 차이는 새로운
관측 데이터를 추가하는 것이 아니라 이 공통 입력에서 interaction을 구성하는
방식이다.

### 2.2 history-aware 입력

DIN, DIEN, HyFormer는 정적 row에 더해 반드시 `event_ts`보다 이른 이벤트만
history로 받는다. 같은 timestamp의 이벤트는 포함하지 않아 현재 label 누출을
방지한다.

- context: `user_id`, user/profile 4개, `event_hour`, `event_dow` (7 fields)
- target: `item_id`, category 2개, `item_type`, `upload_type` (5 fields)
- recommendation history: target 5 fields, `click`, `like`, `follow`, `forward`,
  `search`, `search_photo_related`, 과거 `playing_time`/`duration_ms` bucket
- search history: `search_source`, 첫 결과 `item_id`, click-result-count bucket,
  result-count bucket
- 기본 최대 길이: recommendation 50, search 10

과거 이벤트의 사후 신호는 이미 관측이 끝난 history이므로 사용할 수 있지만,
현재 target row의 사후 신호는 사용하지 않는다.

## 3. Non-sequential CTR baselines

### 3.1 DeepFM (IJCAI 2017)

구현: `src/kuaisar_xtr/model/deepfm.py`

각 field는 독립 embedding table을 사용한다. FM과 deep branch는 같은
`embedding`을 공유하고, first-order linear branch는 별도의 1차원 embedding을
사용한다.

```text
logit = first_order + second_order_FM + DNN(flatten(embeddings))
second_order_FM
      = 1/2 * sum((sum_i e_i)^2 - sum_i(e_i^2))
```

DNN은 설정의 `hidden_dims`마다 Linear, BatchNorm, ReLU, Dropout(0.1)을
적용한 뒤 scalar logit을 낸다. 원 논문의 핵심인 FM/deep embedding 공유와
end-to-end joint training을 구현한다. 별도 데이터나 수동 cross는 필요 없다.

### 3.2 DCNv2 (WWW 2021)

구현: `src/kuaisar_xtr/model/dcnv2.py`

12개 field embedding을 flatten한 `x0`에 full-rank CrossNetV2 layer 세 개를
적용한다.

```text
x_(l+1) = x_l + x_0 * (W_l x_l + b_l)
```

deep branch는 같은 `x0`에 MLP를 적용한다. 현재 구현은 논문의 parallel
구성으로, 마지막 cross vector와 마지막 deep hidden vector를 concatenate한 뒤
최종 linear layer로 logit을 출력한다. low-rank/MoE 변형은 사용하지 않는다.

### 3.3 Wide & Deep (DLRS 2016)

구현: `src/kuaisar_xtr/model/wide_deep.py`

```text
logit = raw_feature_linear + crossed_feature_linear
        + DNN(flatten(field_embeddings))
```

wide branch는 12개 raw categorical field의 1차 linear term과 다음 여섯
cross term을 합한다.

```text
user_id × item_id
rec_active_level × item_type
search_active_level × item_type
first_level_category_name_en × second_level_category_name_en
item_type × upload_type
event_hour × rec_active_level
```

이 목록은 Amazon 데이터 구현이나 FuxiCTR의 default가 아니다. 원 논문의
cross-product 아이디어를 KuaiSAR schema에 적용해 이 프로젝트에서 선택한
수동 feature engineering이다. 따라서 보고서에는
`KuaiSAR-specific manually selected crosses`로 표기한다.

각 pair는 두 정수 ID를 먼저 XOR 기반으로 섞은 뒤 `cross_bucket_size`로
modulo하여 bounded embedding table을 조회한다. 이는 추가 관측 데이터가 아니라
동일한 12개 필드의 파생 표현이다. hash collision은 가능하다.

## 4. History-aware CTR baselines

### 4.1 DIN (KDD 2018)

구현: `src/kuaisar_xtr/model/din.py`

입력 계약은 다음과 같다.

```text
DINInput(
    context_features,
    target_features,
    history_features,
    history_lengths,
)
```

recommendation과 search 이벤트를 시간순으로 합친 history를 사용한다. target과
history는 embedding table을 공유한다. Local Activation Unit은 각 과거 행동
`k`와 target `q`에 대해 `[q, k, q-k, q*k]`를 sigmoid MLP에 넣고, padding을
mask한 scaled softmax attention으로 user interest를 만든다.

최종 head 입력은 다음을 concatenate한다.

```text
context_embedding, attended_interest, target_embedding,
attended_interest * target_embedding
```

prediction MLP는 BatchNorm과 Dice activation을 사용하며 loss는 binary BCE다.
DIN은 history 순서를 recurrent하게 모델링하지 않고 target과 관련된 과거
행동을 선택하므로 history-aware baseline으로 분류한다.

### 4.2 DIEN (AAAI 2019)

구현: `src/kuaisar_xtr/model/dien.py`

```text
DIENInput(
    context_features,
    target_features,
    history_features,
    history_lengths,
    negative_history_features,
)
```

시간순 merged history를 GRU interest extractor에 넣고, target-conditioned
attention을 계산한 뒤 AUGRU로 interest evolution을 수행한다. prediction head는
context, target, history sum, target-history product, evolved interest를 입력받고
Dice MLP로 logit을 출력한다.

학습 때 auxiliary objective를 위해 각 positive history item과 다른 item을
training item pool에서 결정론적으로 sampling한다. recommendation negative의
category/type은 sampling된 같은 item의 side information을 사용한다. search
negative는 first-result item ID만 바꿔 auxiliary shortcut을 막는다.

```text
total_loss = BCE(label, logit) + alpha * auxiliary_loss
```

auxiliary loss는 이전 GRU state와 실제 다음 item을 positive class, sampling한
item을 negative class로 구분하는 two-class network의 cross entropy다. padding과
길이 1 이하 history는 mask하며, 기본 `alpha`는 1.0이다. validation/test에서는
negative history 없이 main logit만 계산한다.

### 4.3 HyFormer (SIGIR 2026 implementation)

구현: `src/kuaisar_xtr/model/hyformer.py`

모델 본체는 `KDD_submission/hyformer/hyformer_local/model_training/model.py`의
PCVRHyFormer 구조를 이식했고, trainer adapter가 KuaiSAR schema를 `ModelInput`으로
변환한다.

```text
ModelInput(
    user_int_feats,
    item_int_feats,
    user_dense_feats,
    item_dense_feats,
    seq_data,
    seq_lens,
    seq_time_buckets,
)
```

KuaiSAR 적용 설정은 다음과 같다.

- user/item dense feature가 없어 각각 shape `[B, 0]`의 빈 tensor 사용
- non-sequence categorical feature는 user group 1개와 item group 1개로 token화
- `rec`과 `search`를 별도 sequence domain으로 유지
- 각 domain에 과거 경과시간의 log bucket 제공
- domain별 query token 생성 후 MultiSeqHyFormer block 두 개 적용
- transformer sequence encoder, full RankMixer, `num_queries=1`, binary output 1개
- 현재 설정은 RoPE를 끄고 non-causal encoder를 사용하되 cutoff 이전 history만 입력

`[B, 0]`은 누락 데이터가 아니라 원 구현의 dense 입력 계약을 유지하면서 현재
KuaiSAR 실험에 dense feature가 없음을 나타낸다. loss는 공통 binary BCE다.

## 5. 모델 간 데이터 공정성

| 비교 | 공통 정보 | 모델 고유 처리 |
|---|---|---|
| DeepFM / DCNv2 / Wide & Deep | 정적 12개 field | FM, CrossNetV2, 수동 hashed cross |
| DIN / DIEN / HyFormer | 동일 context/target와 cutoff 이전 rec/search history | attention, GRU+AUGRU, multi-domain transformer |
| Non-seq 대 Seq | 현재 row의 정적 feature | Seq만 과거 history 추가 |

Wide & Deep의 explicit cross는 추가 원본 데이터가 아니라 모델 고유의 feature
transformation이다. 다만 사람이 선택한 inductive bias이므로 cross 목록과 bucket
크기를 실험 전에 고정하고 결과 보고서에 공개해야 한다. 필요하면 cross를 제거한
Wide & Deep ablation을 별도로 기록한다.

## 6. 구현 파일과 trainer 연결

| 역할 | 파일 |
|---|---|
| 공통 field embedding | `src/kuaisar_xtr/model/common.py` |
| 모델 registry / builder | `src/kuaisar_xtr/model/__init__.py` |
| 정적/sequence batch, history, negative sampling | `src/kuaisar_xtr/data.py` |
| 모델별 input adapter, loss 분기, train/eval | `src/kuaisar_xtr/trainer.py` |
| processed schema | `src/kuaisar_xtr/constants.py`, `data/processed/manifest.json` |

모델 정의를 바꾸거나 새로운 feature를 추가할 때에는 이 문서, processed
manifest, trainer adapter와 해당 모델 test를 함께 갱신한다.
