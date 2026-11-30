# END 30 Sequence Baseline 작업 가이드

`end_30m`을 sequence baseline(HyFormer와 추가 baseline 2개)으로 실험하기 위한 인계 문서다.
라벨 정의와 데이터 변경 배경은 [END30_REDEFINITION.md](END30_REDEFINITION.md)를 먼저 읽는다.

- **필수**: 모든 baseline이 지켜야 하는 규칙이다. 어기면 미래 정보 누설이나 잘못된 비교가 생긴다.
- **기본값**: 근거와 함께 정해둔 값이다. 다른 의견이 있으면 반영하고, 바꾸면 이 문서와 config에 기록한다.
- **결정 필요**: 아직 정하지 않은 항목이다.

> **현재 기본 구성** (의견이 있으면 반영한다)
> - 이력은 최근 N개로 자른다. 추천 `N_rec = 50`, 검색 `N_search = 10`(세션) (3.5)
> - 세 모델이 공통 로더를 쓰고, 단일 시퀀스 모델은 HyFormer와 같은 토큰을 시간순으로 합쳐 받는다 (6절)
> - 검색은 세션 1개를 토큰 1개로 만든다. 클릭 수는 반영하고, 클릭한 item과 검색어(`keyword`)는 쓰지 않는다 (3.4)
> - 직전 묶음의 결과 값은 가리지 않는다 (3.2)
> - END는 1:10 샘플 없이 `original`만 실험한다 (2절)

## 1. 현재 상태

| 항목 | 상태 |
|---|---|
| 라벨 `end_30m`, split | 완료 (`data/processed/original`) |
| 이벤트 테이블 | 완료 (`data/processed/events/`) |
| HyFormer 모델 코드 | 있음 (`src/kuaisar_xtr/model/hyformer.py`, KDD 구현 이식). 학습 코드와는 미연결 |
| 시퀀스 로더 | **없음** (이 문서 4절) |
| trainer 연결 | **없음**. 현재 trainer는 정적 feature 12개 텐서만 모델에 넘긴다 |
| END 실행 config | 단일 시점 baseline용은 있음(`configs/end_30m.json`, DeepFM·DCNv2, `original`). sequence baseline용은 **없음** |
| 추가 baseline 2개 | **결정 필요** |
| 시퀀스 범위와 길이 | 기본값: 최근 N개, `N_rec = 50`, `N_search = 10` |
| 검색 토큰 구성 | 기본값: 세션 1토큰, 클릭 수 반영, 클릭 item·검색어 제외 |


## 2. 데이터

### 예측 행 (`original/{train,valid,test}.parquet`)

한 행이 노출 1개다. 컬럼은 정적 feature 12개, 라벨 5개, `event_ts`다.

- `end_30m`이 NULL인 행(1,581개, 모두 test 마지막 30분)은 학습과 평가에서 뺀다. 기존 `ParquetBatchDataset`이 이미 이렇게 처리한다.
- `event_ts`(ms)는 feature가 아니라 시퀀스를 자르는 기준 시각 `T`다.
- END는 원래 양성:음성이 약 1:14(양성 6.6%)라 1:10 샘플이 학습 분포를 거의 바꾸지 않는다. 그래서 `original`만 실험한다. 전처리는 다른 task와 같은 방식으로 `sampled_1_10/end_30m/train.parquet`도 만들지만 쓰지 않는다.

### 이벤트 테이블 (`events/`)

| 파일 | 단위 | 정렬 |
|---|---|---|
| `rec_events.parquet` (14,605,716행) | 추천 노출 1개 | `user_id, event_ts, 파일 순서` |
| `search_events.parquet` (5,059,169행) | 검색 결과 1개 | `user_id, session_ts, search_session_id, position` |
| `user_offsets.parquet` (25,877행) | 사용자 1명 | `user_id` |

컬럼 정의는 [END30_REDEFINITION.md](END30_REDEFINITION.md)의 "이벤트 테이블"에 있다. 인코딩 사전과 vocab 크기는 `manifest.json`의 `events` 항목에 있다.

- 사용자 `u`의 추천 이력은 `rec_events[rec_start:rec_end]`, 검색 이력은 `search_events[search_start:search_end]`다. `user_offsets`에서 `u`의 행을 찾아 쓴다.
- `user_id`는 1부터 연속이고 `user_offsets`도 `user_id` 순이라, `user_offsets.iloc[user_id - 1]`로 바로 찾을 수 있다.

## 3. 시퀀스 구성 규칙

### 3.1 시점 (필수)

예측 행의 시각을 `T = event_ts`라 한다.

- 추천 시퀀스: 같은 사용자의 `rec_events` 중 `event_ts < T`인 이벤트만 쓴다. 같은 묶음(`event_ts == T`)은 **제외**한다.
- 검색 시퀀스: 같은 사용자의 검색 세션 중 `session_ts < T`인 세션만 쓴다.
- 이 조건은 `<`(strict)다. `<=`로 쓰면 현재 노출과 함께 내려온 item이 들어간다.

### 3.2 직전 묶음의 결과 값 (참고, 처리하지 않음)

`rec_inter`는 결과 값(`playing_time`, `like` 등)을 노출 시각 행에 붙여 기록하고, 결과가 실제로 언제 일어났는지는 기록하지 않는다. 앱이 현재 묶음을 다 보기 전에 다음 묶음을 요청하므로, `T` 직전 묶음의 결과 일부는 `T` 이후에 일어난 것일 수 있다. 직전 묶음의 시청이 `T`를 넘긴 경우가 33%다.

END 라벨에 대한 영향을 측정했다(직전 묶음이 있는 314만 묶음, 단일 feature AUC).

| 직전 묶음 정보 | AUC |
|---|---:|
| 시청 시간 합 (기록된 값 그대로) | 0.519 |
| 시청 시간 합을 `T`까지로 자른 값 (누설 없음) | 0.513 |
| 좋아요 여부 | 0.503 |
| 직전 묶음 → `T` 간격 (참고) | 0.647 |

누설로 늘어나는 예측력이 0.006 수준이다. END는 `T` 이후 30분의 공백을 보는데, 새는 정보는 `T` 직후 1~2분의 시청이라 거의 상관이 없다. 그래서 **가리지 않고 기록된 값을 그대로 쓴다**. 보고서 한계에는 한 줄로 적는다.

### 3.3 추천 시퀀스 (기본값)

- 노출 1개를 토큰 1개로 둔다.
- 토큰 feature: `item_id`, `first_level_category_name_en`, `second_level_category_name_en`, `item_type`, `upload_type`, 결과 값(`click`, `like`, `follow`, `forward`, `search`, `search_photo_related`, `playing_time` 구간)
- `duration_ms`는 영상 길이라 노출 정보로 써도 된다.

### 3.4 검색 시퀀스 (기본값: 세션 1개 = 토큰 1개)

`search_events`는 결과 1개가 1행이다. 세션당 결과는 중앙값 5개이고 수백 개인 세션도 있어서, 행을 그대로 쓰면 최근 검색 한두 번이 시퀀스를 채운다. 클릭한 결과만 쓰면 클릭 없는 세션(38%)이 사라진다. 그래서 **세션 단위로 묶어** 토큰 1개를 만든다.

| 토큰 feature | 만드는 법 |
|---|---|
| `search_source` | 세션의 값 그대로 |
| 첫 결과 item | `position = 0`인 결과의 `item_id`. 문서상 자동 재생되는 영상이다. 자리표시 값(0)이면 0(missing) |
| 클릭 결과 수 | 코드 1 = 0개, 2 = 1개, 3 = 2개, 4 = 3개 이상 |
| 결과 수 | 코드 1 = 1개, 2 = 2~5개, 3 = 6~10개, 4 = 11개 이상 |

- **클릭 없는 세션(38%)도 토큰으로 남긴다.** "검색했지만 클릭하지 않음"은 END에 의미 있는 신호일 수 있다. 이런 세션은 클릭 결과 수가 코드 1(0개)이다. 클릭한 결과만 시퀀스에 넣으면 이 세션들이 사라지므로 그렇게 하지 않는다.
- **무엇을 클릭했는지는 넣지 않는다(기본값).** END에는 클릭 여부가 더 직접적인 신호이고, 검색 내용은 첫 결과 item이 어느 정도 대신한다. 클릭한 item을 넣자는 의견이 있으면 "첫 클릭 item" feature로 추가할 수 있다. 이때 클릭이 없는 세션에는 0(패딩)이 아닌 별도 번호(item vocab + 1)를 써야 한다.
- 구간 코드는 1부터 시작한다. 0은 패딩이다.

검색어(`keyword`)는 단어별 해시 토큰 목록이다. 세션당 토큰 수는 중앙값 3개(상위 10% 5개)이고, 서로 다른 토큰은 약 10.7만 개, 최댓값은 `manifest["events"]["vocab_sizes"]["keyword_max_token"]`(4,233,919)이다. **기본값은 쓰지 않음**이다. 써야 한다는 의견이 있으면 아래 선택지 중에서 정해 반영한다.

| 선택지 | 방법 | 장점 | 단점 |
|---|---|---|---|
| 첫 토큰만 | `keyword[0]`을 세션 토큰의 ID feature 하나로 넣는다 | 단순하다. 위치당 값 하나라 HyFormer 시퀀스 형식(`[B, S, L]`)에 그대로 들어간다 | 나머지 단어를 버린다. 첫 단어가 핵심이라는 보장이 없다 |
| 앞 K개 평균 | 앞 K개 토큰을 같은 임베딩으로 조회해 평균한다(0은 패딩으로 제외) | 검색어 정보를 가장 많이 쓴다 | HyFormer **시퀀스** 입력은 위치당 feature 값 하나만 받으므로 평균 기능을 직접 추가해야 한다(multi-value 평균은 정적 feature tokenizer에만 있다). K개를 별도 feature 칸으로 넣으면 같은 단어가 칸마다 다른 임베딩을 갖는다. 다른 두 baseline에도 같은 처리를 넣어야 한다 |
| 쓰지 않음 | 검색 경로, 첫 결과 item, 클릭 수, 결과 수만 쓴다 | 가장 단순하고 모든 모델에 동일하게 적용된다 | 검색 의도 정보를 잃는다. 클릭 없는 세션(38%)은 검색어가 유일한 내용 단서다 |

END는 "떠나는가"를 맞히는 문제라 검색어 내용보다 검색 여부와 클릭 여부가 더 직접적인 신호일 가능성이 크다. 그래서 쓰지 않음으로 시작하고, 필요하면 첫 토큰만 또는 앞 K개 평균을 추가 실험으로 비교한다. 검색어는 `search_events`에 그대로 남아 있으므로 나중에 추가해도 데이터를 다시 만들 필요가 없다.

### 3.5 범위와 길이 (기본값)

이력은 시간 윈도우가 아니라 **최근 N개**로 자른다. 추천 `N_rec = 50`, 검색 `N_search = 10`(세션)이다.

- 최근 N개는 추천 모델에서 일반적인 방식이다. 토큰마다 시간 구간(3.8)이 붙어 있어 도메인 간 기간 차이를 모델이 알 수 있다. 시간 윈도우를 쓰면 오래 쉬다 온 사용자의 시퀀스가 비어 END에 중요한 공백 정보를 잃는다.
- `N_rec = 50`은 HyFormer `seq_top_k` 기본값과 같고, DIN/BST 계열에서 흔히 쓰는 범위(20~50)다. 중앙값 85분을 덮고, 92%의 행이 50개를 채운다.
- `N_search = 10`: 검색은 드물어서 20으로 잡으면 다 차는 행이 24%뿐이다. 10이면 42%가 채우고 중앙값 3.8일을 덮는다.
- 두 길이는 달라도 된다. HyFormer는 domain마다 별도 텐서를 받고, 길이 0인 행도 동작한다(확인함).

같은 N개라도 도메인마다 덮는 기간이 다르다(무작위 20만 행, 중앙값).

| 이력 | 덮는 기간 (중앙값) | N개 이상 있는 행 |
|---|---:|---:|
| 추천 최근 50개 | 85분 | 92% |
| 추천 최근 100개 | 6.5시간 | 86% |
| 검색 최근 10세션 | 3.8일 | 42% |
| 검색 최근 20세션 | 5.1일 | 24% |

예측 시점 이전에 쌓인 이력 길이는 아래와 같다.

| 예측 시점 이전 이력 | train | test |
|---|---:|---:|
| 추천 이벤트 수 (중앙값) | 523 | 1,987 |
| 추천 이벤트 50개 이상인 행 | 90.1% | 99.5% |
| 검색 세션 수 (중앙값) | 6 | 18 |
| 검색 세션 0개인 행 | 11.9% | 0.5% |
| 검색 세션 20개 이상인 행 | 19.2% | 46.2% |

데이터가 5/22에 시작해서 train 초반 행은 이력이 짧다. test로 갈수록 이력이 길어진다. 실제 사용자 이력이 짧은 게 아니라 관측이 늦게 시작된 탓이므로 보고서 한계로 적는다.

### 3.6 정렬과 패딩 (필수)

- 시퀀스는 **오래된 것 → 최신** 순서로 놓는다.
- 유효 토큰은 앞(`0..len-1`)에, 패딩은 뒤에 둔다. 길이 `len`을 함께 넘긴다.
- HyFormer는 이 형식을 가정한다(`_make_padding_mask`, `_gather_top_k`: 유효 구간의 마지막 `top_k`개를 최신으로 본다).
- 다른 형식(오른쪽 정렬 등)을 요구하는 모델은 모델 어댑터 안에서 바꾼다. 로더 출력은 하나로 통일한다.

### 3.7 값 인코딩 (필수)

HyFormer의 시퀀스 임베딩은 모든 feature에서 **0을 패딩**으로 쓴다(`padding_idx=0`). 그래서 다음을 지킨다.

- ID와 hash feature(`item_id`, 카테고리 등)는 이미 1부터 시작하고 0은 missing이다. 그대로 쓴다.
- **0/1 플래그는 그대로 넣으면 안 된다.** 값 0("안 함")이 패딩 임베딩(0 벡터)이 된다. `1 = 안 함, 2 = 함`으로 바꾼다(원래 값 + 1).
- 연속값(`playing_time`, `duration_ms`)은 로그 구간 번호로 바꾼다(3.8). 원래 값이 없거나 0인 경우도 1 이상의 구간에 넣는다.
- vocab 크기는 "최댓값"을 넘기고, 임베딩 크기는 `vocab + 1`이다. item은 `manifest["events"]["vocab_sizes"]["item_id"]`(6,890,706)를 쓴다.
  - 정적 feature의 item vocab(4,046,367)과 다르다. 정적 입력과 시퀀스가 item 임베딩을 공유하는 모델이면 큰 쪽을 쓴다.

### 3.8 시간 정보와 연속값 구간 (기본값)

**왜 구간 번호로 바꾸나.** 시퀀스 모델은 토큰의 각 값을 임베딩 표에서 찾아 쓰므로 정수 번호만 받는다. "몇 초 전", "몇 ms 시청" 같은 숫자는 그대로 넣을 수 없어서, 범위를 여러 칸으로 나누고 몇 번째 칸에 속하는지로 바꾼다.

**왜 로그 스케일로 나누나.** 같은 간격으로 나누면 짧은 시간의 차이가 한 칸에 뭉개진다. 예를 들어 데이터 전체 기간(19일)을 같은 간격 64칸으로 나누면 한 칸이 약 7시간이 된다.

| 예측 시점보다 | 같은 간격 64칸 | 로그 구간 (아래 공식) |
|---|---:|---:|
| 1초 전 | 1 | 2 |
| 1분 전 | 1 | 6 |
| 30분 전 | 1 | 11 |
| 6시간 전 | 1 | 15 |
| 1일 전 | 4 | 17 |
| 7일 전 | 24 | 20 |

같은 간격으로 나누면 1초 전(지금 보는 중)과 30분 전(이미 쉬는 중)이 같은 칸이 되어 구분되지 않는다. END에서는 이 차이가 가장 중요한 신호다. 반대로 7일 전과 7일 7시간 전처럼 의미 없는 차이에 칸을 쓰게 된다. 로그 스케일은 짧은 시간은 잘게, 긴 시간은 크게 나누어 이 문제를 피한다.

**time bucket.** 각 토큰에 예측 시점 `T`보다 얼마나 전인지를 구간 번호로 붙인다.

```
delta_s = (T - token_ts) / 1000                      # token_ts: 추천은 event_ts, 검색은 session_ts
bucket  = 1 + min(63, floor(log2(1 + delta_s)))      # 1..64, 0은 패딩
```

- 0은 패딩이라 번호는 1부터 시작한다.
- 상한 64는 HyFormer 기본 `num_time_buckets=65`(패딩 포함)에 맞춘 값이다. 데이터 기간이 19일이라 실제로는 1~21번 정도만 쓰인다.

**연속값 구간.** `playing_time`, `duration_ms`도 같은 이유로 로그 구간 번호로 바꾼다. 기본값은 time bucket과 같은 공식을 초 단위 값에 적용하는 것이다(`1 + min(63, floor(log2(1 + 값_초)))`). 그러면 시청 2초, 30초, 3분이 서로 다른 번호가 된다. 값이 없으면 0(패딩)이 아닌 1로 둔다.

## 4. 로더 구현 방법

이벤트 테이블은 메모리에 올려도 되는 크기다(추천 1,460만 행, 검색 세션 45만 개). 정렬과 offset이 이미 되어 있으니 행마다 이분 탐색으로 자른다.

```python
# 시작할 때 한 번
rec = 열별 numpy 배열 (user_id, event_ts, item_id, ...)
sess = search_events를 세션 단위로 집계한 배열 (user_id, session_ts, 토큰 feature...)
       # 세션 집계 결과도 (user_id, session_ts) 순이므로 사용자별 offset을 다시 계산한다
off = user_offsets (user_id - 1로 인덱싱)

# 예측 행 하나 (user_id=u, event_ts=T), 최근 N_rec개 (3.5)
s, e = off.rec_start[u-1], off.rec_end[u-1]
end = s + np.searchsorted(rec.event_ts[s:e], T, side="left")   # event_ts < T 인 마지막 위치 + 1
start = max(s, end - N_rec)
tokens = rec[start:end]                                         # 오래된 것 -> 최신
# 3.7: 플래그 +1, 연속값 구간화 / 3.8: time bucket / 3.6: 뒤쪽 패딩, len 기록
```

- `side="left"`가 `event_ts < T`를 보장한다. 같은 묶음은 빠진다.
- 배치 단위로 numpy 벡터화하면 빠르다. `num_workers`를 쓸 때는 배열을 전역으로 한 번만 읽어 fork로 공유한다.
- 예측 행은 기존 `ParquetBatchDataset`으로 읽고(셔플, NULL 제외, 배치 채우기 그대로), 배치마다 `user_id`와 `event_ts`로 시퀀스를 붙이는 방식이 가장 단순하다. 이때 `event_ts`도 읽도록 컬럼에 추가해야 한다.

## 5. 학습 코드 연결

현재 `trainer.run_experiment`는 `model(x)`에 정적 feature 텐서 하나만 넘긴다. sequence baseline에는 다음이 필요하다.

1. **배치 형식**: `(정적 feature 12개, 시퀀스 dict, 길이 dict, time bucket dict, label)`
2. **모델 어댑터**: 배치를 각 모델 입력으로 바꾼다. HyFormer는 `ModelInput`이다.
3. **출력**: HyFormer는 `(B, action_num)` logit을 낸다. `action_num=1`로 두고 `(B,)`로 줄인다.
4. **평가와 조기 종료**: 기존과 같다. valid AUC 기준 조기 종료, test AUC/LogLoss, 같은 seed 3개.

trainer를 분기하거나 sequence 전용 run 함수를 만든다. 결과 파일 형식(`metrics.json`, `history.json`)은 기존과 같게 유지해야 `aggregate`가 그대로 동작한다.

### HyFormer 설정 시 주의

- `user_int_feature_specs`와 `item_int_feature_specs`는 `(vocab, offset, length)` 목록이다. 정적 12개를 user 쪽(`user_id`, 프로필 4개, `event_hour`, `event_dow`)과 item 쪽(`item_id`, 카테고리 4개)으로 나눠 넣는다. dense는 없으므로 `user_dense_dim=item_dense_dim=0`이다.
- `seq_vocab_sizes={"rec": [...], "search": [...]}`처럼 domain마다 feature별 vocab 목록을 준다.
- `rank_mixer_mode='full'`이면 `d_model`이 `num_queries × domain 수 + 정적 토큰 수`로 나누어떨어져야 한다. 안 맞으면 생성자에서 에러가 난다.
- `seq_top_k`(기본 50)보다 긴 시퀀스는 첫 블록에서 최신 `top_k`개만 query로 쓴다.
- 사용 예시는 `tests/test_models.py`의 `_hyformer_kwargs`, `_hyformer_input`에 있다.

## 6. 추가 baseline 2개 고를 때

- **(필수)** 세 모델은 같은 정보를 받는다. 미래 정보 차단·인코딩·시간 구간·길이를 처리하는 **공통 로더 하나**를 두고, 모델별로는 모양만 바꾸는 변환 단계를 둔다. 다른 건 모델 구조뿐이어야 비교가 공정하다.
- HyFormer는 추천과 검색을 domain 두 개로 받는다.
- domain을 하나만 받는 모델(예: DIN, SASRec/BST 계열)은 HyFormer가 받는 **추천 토큰과 검색 토큰을 그대로 `token_ts` 기준으로 합친** 시퀀스(길이 `N_rec + N_search`)를 받는다.
  - 각 토큰에 종류 feature(1 = 추천, 2 = 검색)를 붙인다. 해당하지 않는 feature(예: 검색 토큰의 `like`)는 0으로 채운다. 종류 feature로 구분되므로 0 벡터여도 문제없다.
  - 합친 이력에서 최근 N개를 새로 뽑으면 추천이 훨씬 많아 검색 토큰이 거의 빠지고, HyFormer와 보는 정보가 달라진다. 그렇게 하지 않는다.
- target attention 계열(DIN 등)은 현재 노출 item을 query로 쓴다. 정적 `item_id`와 시퀀스 `item_id`가 같은 임베딩을 쓰도록 큰 vocab을 쓴다(3.7).
- 단일 시점 baseline(DeepFM, DCNv2, 미정 1개)도 같은 END 데이터에 정적 feature만으로 실행한다(`./run.sh end30`). 예측 행, split, 지표가 같으므로 sequence baseline 결과와 바로 비교할 수 있다. sequence baseline도 `original` 조건과 같은 정적 feature 12개를 써야 이 비교가 성립한다.

## 7. 정한 값과 남은 결정 (바꾸면 여기와 config에 기록)

| 항목 | 현재 값 |
|---|---|
| 이력 범위 | 최근 N개 (3.5) |
| `N_rec`, `N_search` | 50, 10 (3.5) |
| 로더 구조, 단일 시퀀스 모델 입력 | 공통 로더 + 같은 토큰을 시간순으로 합침 (6절) |
| 검색 토큰 feature | 세션 1토큰, 표 3.4. 클릭 item·검색어 제외 |
| 직전 묶음 결과 값 | 가리지 않음 (3.2) |
| 연속값 구간 | time bucket과 같은 로그 구간 공식, 초 단위 (3.8) |
| time bucket | `1 + min(63, floor(log2(1 + delta_s)))` (3.8) |
| 추가 baseline 2개 | 결정 필요 |
| regime | `original`만 (2절) |

## 8. 실행 전 확인 목록

- [ ] 무작위 행 1,000개에서 모든 시퀀스 토큰의 시각이 `T`보다 작다.
- [ ] 같은 묶음(`event_ts == T`) 노출이 시퀀스에 없다.
- [ ] 플래그에 0이 없다(패딩 위치 제외). 모든 값이 `0..vocab` 범위다.
- [ ] 유효 토큰이 앞에 오고 오래된 것 → 최신 순서다. `len`이 실제 유효 토큰 수와 같다.
- [ ] 손으로 계산한 작은 예시(사용자 1명, 이벤트 몇 개)와 로더 출력이 같다. 테스트로 남긴다.
- [ ] `--max-train-steps 2`로 세 모델이 모두 forward/backward 된다.
- [ ] 결과 폴더 이름이 `{model}__end_30m__original__seed{seed}` 형식이다.
