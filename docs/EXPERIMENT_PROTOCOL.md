# Experiment Protocol

## 고정 조건

1. 모든 모델은 같은 `data/processed/manifest.json`으로 생성된 split을 사용한다.
2. split은 random row split이 아니라 event time 80/10/10이다.
3. user/item은 collision 없는 contiguous ID, 나머지 categorical 값은 deterministic hash로 인코딩하며 0은 missing/padding이다.
4. `sampled_1_10`은 train negative만 task별 최대 positive의 10배로 제한한다.
5. validation/test는 항상 original distribution이다.
6. validation AUC로 early stopping하고 best checkpoint에서 test AUC/LogLoss를 한 번 계산한다.
7. 기본 seed 42 결과를 본 실험으로 삼고, 최종 표에는 42/43/44 3-seed 평균과 표준편차를 추가한다.

## 라벨 정의

모든 task의 모집단은 `rec_inter`의 전체 노출 행이다.

| Task | Positive |
|---|---|
| click | `rec_inter.click > 0` |
| like | `rec_inter.like > 0` |
| search | `rec_inter.search > 0` |
| follow | `rec_inter.follow > 0` |
| forward | `rec_inter.forward > 0` |
| end_30m | 노출 묶음 이후 같은 사용자의 다음 활동(추천 묶음 또는 검색 세션)까지 1,800초 초과 |

`end_30m` 세부 규칙:

- 추천 묶음은 `rec_inter`의 `(user_id, timestamp)`, 검색 세션은 `src_inter`의 `(user_id, search_session_id)`이며 세션 시각은 `min(search_session_timestamp)`이다.
- 다음 활동은 노출 묶음 시각보다 **이후 시각**의 활동만 본다. 같은 묶음의 다른 행은 제외한다.
- 다음 활동이 없으면 관측 종료 시각(R·S 전체 최대 시각)까지 1,800초 초과로 남았을 때 1, 아니면 `NULL`이다. `NULL`은 학습·평가에서 제외한다.
- 경계는 모두 초과(`>`)다. 정확히 1,800초면 0이다.

## Feature policy

허용: user/item ID, user profile categorical 4개, item category/type 4개, event hour/day-of-week.

금지: 현재 interaction의 `duration_ms`, `playing_time`, 모든 target action, 미래 interaction에서 파생한 feature. END label 계산에 쓴 다음 활동 시각과 `src_inter`는 정적 feature로 저장하지 않는다. split 파일의 `event_ts`는 이벤트 테이블에서 시퀀스를 자르는 기준 시각이며 feature가 아니다.

Sequence 입력(`end_30m` baseline): 이벤트 테이블(`events/`)에서 예측 행의 `event_ts`보다 이전 시각 이벤트만 사용한다(추천 `event_ts <`, 검색 `session_ts <`). 길이는 하이퍼파라미터로 둔다.

## 결과 제출 체크리스트

- commit hash와 config 첨부
- `manifest.json` checksum 또는 동일 파일 확인
- 담당 config의 모든 run(models × tasks × regimes)에 대해 `metrics.json` 확인
- OOM이면 batch size만 낮추고 기록
- model architecture나 seed 변경 시 새 run name 사용
- 실패 run은 파일을 덮지 말고 원인 기록

## 4인 merge 규칙

- Member 1/2/3/4는 각각 Like/Search/Follow/Share(`forward`)를 담당한다.
- baseline은 단일 시점 3개(Wide & Deep, DeepFM, DCNv2)와 history-aware 3개(DIN, DIEN, HyFormer)다.
- 행동 task는 단일 시점 baseline을 original/sampled 조건에서 실행한다.
- `end_30m`은 `configs/end_30m.json`의 단일 시점 baseline 3개와 history-aware baseline 3개를 모두 `original` 조건에서 실행해 비교한다.
- history loader는 현재 시각 이전에서 추천 최근 `rec_history_length=50`개와 검색 최근 `search_history_length=10`세션을 선택한다. DIN/DIEN에는 두 domain을 다시 자르지 않고 종류 feature를 붙여 시간순 병합하며, HyFormer에는 같은 token을 domain별로 전달한다.
- DIEN auxiliary negative는 train item 집합에서 해당 positive item을 제외하고 deterministic sampling하며, item ID와 category/type은 같은 item entity에서 함께 가져온다.
- 분담 기준은 task이며 baseline별 담당 분할은 하지 않는다.
- Member별 config 파일의 공통 hyperparameter를 임의 변경하지 않는다.
- 모델 변경은 `src/kuaisar_xtr/model/<model>.py`, 실행 변경은 담당 config에서만 한다.
- 각자 `assignment_{task}.json`과 필요한 `metrics.json`만 공유한다.
- 집계 후 task × regime별 AUC 순위와 original 대비 sampled delta를 보고한다.
