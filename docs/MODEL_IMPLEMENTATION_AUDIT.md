# Baseline model implementation audit

이 문서는 baseline 이름만 같고 구조가 달라지는 일을 막기 위해 비교한 원본과
현재 구현의 대응 관계를 기록한다. 검토 기준일은 2026-12-01이다.

## 고정한 비교 기준

| 모델 | 우선 비교 대상 | 검토 commit |
|---|---|---|
| DIN | [zhougr1993/DeepInterestNetwork](https://github.com/zhougr1993/DeepInterestNetwork) | `9765f96202f849e59ff260c8b46931a0ddf01d77` |
| DIEN | [mouna99/dien](https://github.com/mouna99/dien/blob/master/script/model.py) | `1f314d16aa1700ee02777e6163fb8ca94e3d2810` |
| DCNv2, DeepFM, WideDeep | [reczoo/FuxiCTR](https://github.com/reczoo/FuxiCTR) | `183da1c944ba8930fcdcd54114837c081959d748` |
| HyFormer | 로컬 `KDD_submission/hyformer/hyformer_local/model_training/model.py` | byte-level 동일성 확인 |

DIN/DIEN 원본은 TensorFlow 1 코드이므로 현재 PyTorch 학습 framework에 파일을
그대로 복사하지 않았다. 계산 그래프의 핵심 구성요소를 PyTorch로 옮기고 작은
합성 입력의 forward/backward 테스트를 둔다. 원본에서 확인하기 어려운 일반
CTR layer 동작은 FuxiCTR 구현과 교차 확인했다.

## 구현 판정

| 모델 | 판정 | 현재 구현에서 보존한 핵심 |
|---|---|---|
| HyFormer | 로컬 KDD 구현과 동일 | `PCVRHyFormer`, multi-sequence block, query generation/decoding, time bucket, RoPE 선택지 |
| DIN | 원본 구조의 PyTorch adaptation | target/history embedding 공유, `[q,k,q-k,q*k]` local activation MLP, masked softmax, weighted history, target interaction head |
| DIEN | 원본 구조의 PyTorch adaptation | 1차 GRU interest extractor, 2-class next-behaviour auxiliary loss, target projection, 원본 VecAttGRU 수식, Dice prediction head |
| DCNv2 | FuxiCTR parallel 구조와 정렬 | 같은 flat embedding을 CrossNetV2와 DNN에 입력하고 두 **representation vector**를 concat 후 linear logit |
| DeepFM | FuxiCTR 핵심 구조와 일치 | first-order term + FM second-order term + embedding MLP logit |
| WideDeep | 원 논문/FuxiCTR 구조로 신규 구현 | raw categorical linear term + 6개 hashed cross linear term + embedding MLP logit |

WideDeep의 wide path는 `user_id×item_id`, `rec_active_level×item_type`,
`search_active_level×item_type`, 1·2차 category, `item_type×upload_type`,
`event_hour×rec_active_level`을 모델 내부에서 hash한다. trainer는 정적 12개
feature와 이름 schema만 전달하며 별도 cross tensor를 만들지 않는다.

### DCNv2 수정 사항

이전 코드는 parallel DNN을 1차원 logit으로 먼저 줄인 뒤 CrossNet 출력과
결합했다. DCNv2/FuxiCTR의 parallel 구조는 DNN의 마지막 hidden vector를
CrossNet vector와 결합해야 한다. 현재 `dcnv2.py`는 이 구조로 수정했다.
Cross layer도 `x_l + x_0 * (W_l x_l + b_l)`로 구현하여 bias가 Hadamard
product 안에 포함된다.

### DIN 입력 계약

`DINInput`의 `target_features`와 `history_features` 마지막 축은 같은
field 순서와 vocabulary를 사용한다. 이 두 입력은 동일 embedding table을
공유한다. 기본 DIN은 history 순서 자체를 인코딩하지 않으므로 유효 토큰 순서를
바꿔도 출력이 같다는 테스트를 둔다.

### DIEN 입력 계약과 auxiliary loss

DIEN의 논문/원본 목적함수를 온전히 쓰려면 각 positive history token에 대응하는
negative history가 필요하다. `negative_history_features`가 주어지면
`DIEN.compute_loss()`가 main BCE와 auxiliary next-behaviour loss를 함께 계산한다.
학습 loader는 train item 집합에서 positive item과 다른 item을 deterministic
sampling하고 동일 item의 category/type을 함께 가져온다. 평가에서는 auxiliary
loss를 계산하지 않으므로 negative history를 만들지 않는다.

## 테스트 범위

- 여섯 baseline class의 CPU forward/backward
- HyFormer single-domain input과 원래 `ModelInput` 계약
- DIN의 `DINInput`, DIEN의 `DIENInput`, 빈 history 행, padding mask
- DIEN auxiliary loss와 negative history
- DIN의 history-order invariance
- DCNv2 parallel DNN 마지막 hidden dimension 보존
- 기존 synthetic prepare/train 및 nullable END 처리 회귀 테스트

DIN/DIEN/HyFormer는 공통 `SequenceHistoryStore`와 trainer adapter에 연결되어 있다.
추천·검색 모두 `event_time < prediction_time`인 token만 사용하며, DIN/DIEN은 두
domain을 종류 feature와 함께 시간순으로 병합하고 HyFormer는 같은 token을
domain별 입력으로 받는다. 추천은 최근 50개, 검색은 최근 10세션이며 검색 결과
행은 세션별 1토큰으로 집계한다. time bucket은 초 단위 로그 구간을 사용한다.
DIEN 학습은 `compute_loss()`를 호출해 main BCE와 auxiliary loss를 함께 최적화한다.
