# END30 재정의와 5-task 구성

이번 변경 전체를 정리한 문서다. 데이터 처리 전체를 보고서 형식으로 정리한 문서는 [DATA_PROCESSING.md](DATA_PROCESSING.md)다.

- **바뀐 것**: task를 행동 4개(`like`, `search`, `follow`, `forward`)와 `end_30m`으로 바꿨다. END는 모든 노출에 대해 "다음 추천 또는 검색 활동까지 30분 초과"로 다시 정의했다.
- **추가된 것**: sequence baseline 입력용 이벤트 테이블(`events/`)
- **영향 없는 것**: 행동 task 4개의 라벨, feature, split, 샘플, graph

| 문서 | 내용 |
|---|---|
| [DATA_PROCESSING.md](DATA_PROCESSING.md) | 데이터셋부터 학습 입력까지 전체 데이터 처리 보고서. 정의, 통계, 검증, 한계, 결정 기록, 재현 정보 |
| 이 문서 | 이번 변경의 결정 사항, 라벨 정의, 산출물, 검증, 관측 우려사항, 팀원 조치 |
| [SEQUENCE_BASELINE_GUIDE.md](SEQUENCE_BASELINE_GUIDE.md) | `end_30m` sequence baseline 작업자용 인계 문서. 시퀀스 구성 규칙, 누설 방지, 로더와 trainer 연결 방법 |
| [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) | 전체 실험 규약 |

## 배경

기존 END30은 행동별 조건부 task 4개(`like/search/follow/forward_end_30m`)였고, 같은 사용자의 바로 다음 `rec_inter` 행까지의 간격으로 라벨을 계산했다. 이 방식에는 두 가지 문제가 있었다([issue #1](https://github.com/hun9008/KuaiSAR_DL/issues/1)).

- 같은 요청에서 함께 노출된 옆 행(같은 시각)이 다음 이벤트로 잡혀, 실제 이탈이 END=0이 되었다. 공유 행의 76%가 여기에 해당했다.
- 검색(`src_inter`) 이벤트를 보지 않아, 검색으로 넘어간 사용자가 END=1이 되었다.

회의에서 다음과 같이 정했다.

| 항목 | 결정 |
|---|---|
| Task | `like`, `search`, `follow`, `forward`, `end_30m` 5개 |
| END 모집단 | `rec_inter`의 모든 노출 행 |
| 활동 이벤트 | 추천 묶음(R)과 검색 세션(S) |
| 경계 | 다음 활동 간격과 관측 종료 조건 모두 1,800초 **초과** |
| 관측 종료 | 다음 활동이 없어도 관측 종료까지 1,800초 초과로 남았으면 END=1 |
| 모델 | 행동 task는 단일 시점 baseline. `end_30m`은 단일 시점과 history-aware baseline 모두로 실험해 비교. 종류마다 3개(단일 시점: Wide & Deep, DeepFM, DCNv2 / history-aware: DIN, DIEN, HyFormer) |

## END 라벨 정의

- **추천 묶음(R)**: `rec_inter`를 `(user_id, timestamp)`로 묶은 단위다. 같은 요청에 함께 노출된 4~6개 행이 하나의 묶음이다. 3,175,219개다.
- **검색 세션(S)**: `src_inter`를 `(user_id, search_session_id)`로 묶은 단위다. 세션 시각은 `min(search_session_timestamp)`다. 452,541개다.
- **관측 종료 시각**: R과 S 전체에서 가장 늦은 시각이다(2023-06-10 09:29:59.225, UTC+8).

노출이 속한 묶음의 시각을 `t`라 할 때, 같은 사용자의 R 또는 S 중 `t`보다 **이후 시각**이면서 가장 가까운 활동을 다음 활동으로 본다.

| 조건 | `end_30m` |
|---|---|
| 다음 활동까지 1,800초 초과 | 1 |
| 다음 활동까지 1,800초 이하 | 0 |
| 다음 활동 없음, 관측 종료까지 1,800초 초과 | 1 |
| 다음 활동 없음, 관측 종료까지 1,800초 이하 | NULL (학습·평가 제외) |

같은 묶음의 행은 모두 같은 라벨을 갖는다.

## 산출물 변화

| 파일 | 변화 |
|---|---|
| `original/{train,valid,test}.parquet` | 라벨 8개 → 5개(`end_30m` 추가, `*_end_30m` 삭제). `event_ts`(ms) 컬럼 추가 |
| `sampled_1_10/{task}/train.parquet` | task 폴더 5개 |
| `graphs/` | 변화 없음(행동 4개). `end_30m`용 graph는 없음 |
| `events/rec_events.parquet` | 새로 추가. 추천 노출 1행 = 1행 |
| `events/search_events.parquet` | 새로 추가. 검색 결과 1개 = 1행 |
| `events/user_offsets.parquet` | 새로 추가. 사용자별 `[start, end)` 행 범위 |
| `manifest.json` | version 3. END 정의, 관측 종료 시각, 이벤트 테이블 스키마와 vocab 추가 |

`event_ts`는 입력 feature가 아니라 시퀀스를 자르는 기준 시각이다. 학습 로더는 `manifest["features"]` 12개만 입력으로 읽으므로 기존 학습 코드는 그대로 동작한다.

### 이벤트 테이블

기간으로 나누지 않고 전체를 한 벌만 둔다. valid/test 행도 train 기간의 이력을 볼 수 있어야 하기 때문이다. 시퀀스에는 예측 행의 `event_ts`보다 **이전 시각**의 이벤트만 쓴다(추천 `event_ts <`, 검색 `session_ts <`). 같은 묶음은 제외된다. 사용자 구간은 `user_offsets`의 `[rec_start, rec_end)`, `[search_start, search_end)`로 찾는다.

검색 이력의 세션 단위 집계, 패딩과 인코딩 규칙, 직전 묶음 결과 값에 대한 검토는 [SEQUENCE_BASELINE_GUIDE.md](SEQUENCE_BASELINE_GUIDE.md)에 있다.

`rec_events`는 `rec_inter.csv`의 행을 그대로 옮기고 item 정보를 붙인 것이다. 한 행이 노출 1개다.

| `rec_events` 컬럼 | 원본 | 설명 |
|---|---|---|
| `user_id`, `item_id` | `rec_inter.user_id`, `item_id` | split 파일과 같은 연속 정수 ID로 변환 |
| `event_ts` | `rec_inter.timestamp` | 묶음 전송 시각(ms). split 파일의 `event_ts`와 같은 값 |
| `first_level_category_name_en`, `second_level_category_name_en`, `item_type`, `upload_type` | `item_features.csv` | item 정보. split 파일과 같은 hash 인코딩 |
| `click`, `like`, `follow`, `forward`, `search`, `search_photo_related` | `rec_inter`의 같은 이름 컬럼 | 그 노출에서 결국 일어난 반응(0/1). 반응 시각은 기록되지 않음 |
| `playing_time`, `duration_ms` | `rec_inter`의 같은 이름 컬럼 | 시청 시간, 영상 길이. 원래 값(ms) |

정렬은 `(user_id, event_ts, rec_inter 파일 순서)`다. 같은 묶음 안 행은 원본 파일에 적힌 순서를 유지한다.

`search_events`는 `src_inter.csv`의 행을 그대로 옮긴 것이다. `src_inter`는 검색 한 번(세션)에 보여준 결과 item마다 한 행을 기록한다. 그래서 한 행이 "어떤 검색 세션에서 보여준 결과 1개"다.

| `search_events` 컬럼 | 원본 | 설명 |
|---|---|---|
| `user_id` | `src_inter.user_id` | 연속 정수 ID로 변환 |
| `search_session_id` | `src_inter.search_session_id` | 사용자별 검색 세션 번호 |
| `session_ts` | `src_inter.search_session_timestamp` | 세션 시작 시각(ms). 세션 안 모든 행이 같은 값 |
| `position` | 새로 만든 값 | 세션 안에서 결과가 원본 파일에 적힌 순서(0부터). 0이 첫 결과이며, 문서상 자동 재생되는 영상이다 |
| `search_source` | `src_inter.search_session_source` | 검색 경로(`USER_INPUT`, `SUGGESTION`, `HISTORY` 등)를 정수 코드로 변환. 사전: `manifest["events"]["search_source_codes"]` |
| `keyword` | `src_inter.keyword` | 검색어의 단어별 해시 토큰 목록(list<int64>). 원본 문자열 `"[1, 2]"`을 정수 목록으로만 바꿈 |
| `item_id` | `src_inter.item_id` | 보여준 결과 item. 추천과 같은 ID 체계(아래 참고) |
| `item_type` | `src_inter.item_type` | 결과 종류(`VIDEO`, `LIVE`, `USER` 등)를 정수 코드로 변환. 사전: `manifest["events"]["search_item_type_codes"]` |
| `click_cnt` | `src_inter.click_cnt` | 그 결과를 클릭한 횟수 |
| `click` | 새로 만든 값 | `click_cnt > 0`이면 1 |

예를 들어 원본에서 사용자가 검색 한 번에 결과 3개를 보고 두 번째를 클릭했다면, `search_events`에는 같은 `search_session_id`와 `session_ts`를 가진 3행이 `position` 0, 1, 2로 들어가고 `click`은 0, 1, 0이다.

정렬은 `(user_id, session_ts, search_session_id, position)`다.

### item ID

- 추천 item에 먼저 `1..4,046,367`을 매기고, 검색 결과에만 나온 item 2,844,339개를 그 뒤에 붙였다. 같은 item은 추천과 검색에서 같은 ID다.
- 정적 feature의 item vocab(`manifest["vocab_sizes"]["item_id"]`)은 추천 item 수 그대로다. 행동 task 모델의 임베딩 크기는 바뀌지 않는다.
- 이벤트 테이블용 vocab은 `manifest["events"]["vocab_sizes"]["item_id"]`(6,890,706)를 쓴다.
- `src_inter`에는 `item_id`가 실제 번호 대신 0으로 적힌 검색 결과가 있다. 전체 506만 행 중 약 15.7만 행(3%)이다.

  | 결과 종류(`item_type`) | `item_id = 0`인 행 |
  |---|---:|
  | UNKNOWN | 156,813 |
  | LIVE | 298 |
  | ADVERT | 20 |

  이 0은 "0번 item"이 아니라 어떤 item인지 알 수 없다는 표시로 보인다. 데이터 분포로 판단한 것이고 공식 문서에 명시되어 있지는 않다. 실제 item으로 번호를 매기면 서로 다른 15.7만 개 결과가 item 하나로 묶여 존재하지 않는 인기 item이 생긴다. 그래서 번호를 매기지 않고 `search_events`에서 `item_id = 0`(missing)으로 둔다. 행 자체는 남기므로 그 검색 세션의 존재, 결과 수, 클릭 여부는 그대로 쓸 수 있다.

## 행동 task 4개에 대한 영향

- 라벨, 입력 feature, split 경계, 1:10 샘플, graph가 모두 이전과 같다.
- split 파일에 `event_ts` 컬럼이 늘었지만 학습 입력에는 들어가지 않는다.
- 회귀 확인: DCNv2 `forward` original (seed 42)을 다시 돌렸다. 학습 행 수와 epoch별 valid AUC 흐름이 같고, test AUC는 이전 0.837794, 이번 0.837986으로 GPU 비결정성 범위 안에서 같다.

## 검증

- 테스트 14개가 통과한다. 새로 추가한 테스트는 다음을 확인한다.
  - 같은 묶음 제외, 검색 세션 포함, 정확히 1,800초 경계, 관측 종료 처리
  - item 사전 확장, item 0 처리, 이벤트 테이블 정렬과 offset
  - `end_30m` 1:10 샘플에 NULL이 없음
- 실제 데이터는 전처리 코드와 별도로 원본 csv에서 다시 계산해 대조했다.

| 항목 | 값 |
|---|---:|
| 전체 행 | 14,605,716 |
| `end_30m` = 1 | 963,793 (간격 892,923 + 관측 종료 70,870) |
| `end_30m` = 0 | 13,640,342 |
| `end_30m` = NULL | 1,581 (모두 test 마지막 30분) |
| END 비율 | train 6.58%, valid 6.70%, test 6.69% |
| `end_30m` sampled train | 8,451,509행 (양성 768,319). 만들어지지만 실험에는 쓰지 않음(아래) |

- 행 단위로 다시 계산한 라벨과 파일의 라벨이 모두 일치했다(불일치 0).
- 행동 라벨 양성 수와 split별 행 수가 원본과 일치했다.
- 이벤트 테이블의 행 수, 정렬, offset, 무작위 사용자의 이력이 원본과 일치했다.
- 전처리 시간은 약 1분 20초다.

## 데이터 관측 우려사항

회의에서 정한 대로 라벨 정의와 별도로 기록한다.

1. **5/28 직후 사용자 급감**
   - 6,844명(26.4%)이 5/27~28 주말을 마지막으로 이후 기록이 없다.
   - 하루 활동 사용자가 5/28 16,146명에서 5/29 10,595명으로 줄고 회복되지 않는다(UTC+8 날짜, 추천·검색 활동 기준).
   - 5/29 이후 처음 등장한 사용자는 5/29 32명, 5/30 2명이고 5/31부터는 없다.
   - 수집 중단인지 실제 이탈인지는 논문과 데이터셋 문서로 확인되지 않는다. 논문은 수집 기간(5/22~6/10)과 사용자 선정 조건만 밝히고, 사용자별 로그가 기간 끝까지 빠짐없이 있는지는 말하지 않는다.
2. **관측 종료 처리의 영향**
   - 위 사용자들의 마지막 이벤트는 회의 결정에 따라 END=1로 들어간다.
   - 관측 종료 조건으로 END=1이 된 행은 70,870개이고, 그중 train이 42,059개다.
3. **분포 변화**
   - train은 급감 전후를 모두 포함하고, valid/test는 급감 이후만 포함한다.
   - END 비율은 세 구간이 비슷하지만(6.6~6.7%), 사용자 구성은 다르다.
4. **노출 시각 기준**
   - END는 노출 묶음이 내려온 시각 기준이라 시청 중 공백이 일부 섞일 수 있다.
   - 공유 행 기준으로 END=1 중 약 3%, 라벨이 있는 행의 0.3% 이하로 추정된다.
5. **split 경계**
   - 경계 직전 30분의 train 행은 라벨 계산에 valid 기간 이벤트를 본다.
   - 입력이 아니라 정답 계산이라 미래 정보 누설은 아니며, purge는 적용하지 않았다.
6. **추천 쪽 `search`와 `src_inter`의 대응**
   - `rec_inter`의 `search=1` 중 31.7%는 30분 안에 대응하는 `src_inter` 세션이 없다.
   - `src_inter` 세션의 89.7%는 직전 10분 안에 `rec_inter`의 `search=1`이 없다. 대부분 추천 영상의 돋보기가 아닌 다른 경로로 시작된다.

## 현재 상태와 남은 일

| 항목 | 상태 |
|---|---|
| 라벨, split, 샘플, 이벤트 테이블 | 완료, 검증됨 |
| 행동 task 4개 실행 | 기존 config로 바로 실행 가능 |
| `end_30m` 시퀀스 로더, trainer 연결, 실행 config | 남음 ([가이드](SEQUENCE_BASELINE_GUIDE.md) 4~5절) |
| `end_30m` 단일 시점 baseline 실행 | config 준비됨 (`./run.sh end30`) |
| baseline 선정 (단일 시점 3개, history-aware 3개) | 완료 |
| 시퀀스 구성 | 기본값 정해둠, 의견 있으면 반영 ([가이드](SEQUENCE_BASELINE_GUIDE.md) 상단 "현재 기본 구성") |
| `end_30m` regime | `original`만 실험. 원래 비율이 약 1:14라 1:10 샘플의 의미가 작음 |
| 기존 `runs/`의 `*_end_30m` 결과 | 옛 정의라 사용하지 않음 |

## 팀원 조치

- pull 받은 뒤 데이터를 다시 만든다.

  ```bash
  ./run.sh prepare --raw-dir data/raw/KuaiSAR_v2 --output-dir data/processed --overwrite
  ```

- 행동 task config(`configs/member*.json`)에서 `*_end_30m` task를 지웠으므로 `./run.sh memberN`은 행동 task만 실행한다. `end_30m`은 `./run.sh end30`으로 실행한다.
- `end_30m` sequence baseline 작업은 [SEQUENCE_BASELINE_GUIDE.md](SEQUENCE_BASELINE_GUIDE.md)를 따른다.
