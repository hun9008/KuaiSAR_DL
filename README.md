# KuaiSAR XTR Prediction Framework

KuaiSAR의 추천 노출 로그에서 CTR을 넘어 5개 XTR 태스크(행동 4개 + END)를 동일 조건으로 비교하기 위한 재현 가능한 실험 프레임워크다. 데이터 준비, 시간순 분할, 1:10 negative sampling, 네 baseline 학습, AUC/LogLoss 평가, 체크포인트, 4인 분할 실행과 결과 집계를 한 흐름으로 제공한다.

- 기존 EDA: [reports/kuaisar_v2_eda.md](reports/kuaisar_v2_eda.md)
- XTR 후보 정리: [reports/XTR_candidate.md](reports/XTR_candidate.md)
- END 근거 자료: [reports/시간별 END 전이 분석.pdf](reports/시간별%20END%20전이%20분석.pdf)
- 상세 실험 규약: [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md)
- 데이터 처리 보고서: [docs/DATA_PROCESSING.md](docs/DATA_PROCESSING.md) (수치 재계산: `scripts/data_report_stats.py`)
- 실험 결과 Leaderboard: [LEADERBOARD.md](LEADERBOARD.md)

## 최종 Task 정의

모든 task는 `rec_inter`의 노출 한 행을 예측 단위로 한다.

| Task | key | 정의 | baseline |
|---|---|---|---|
| Like | `like` | 이 노출에서 좋아요를 누르는가 | 단일 시점 |
| Search | `search` | 이 노출을 보다가 돋보기로 검색을 시작하는가 | 단일 시점 |
| Follow | `follow` | 이 노출의 작성자를 팔로우하는가 | 단일 시점 |
| Share | `forward` | 이 노출을 공유하는가 | 단일 시점 |
| END 30 | `end_30m` | 이 노출 뒤 30분 동안 앱 활동이 없는가 | 단일 시점 + sequence |

baseline은 종류마다 3개다. 단일 시점 baseline은 DeepFM, DCNv2와 미정 1개이고, sequence baseline은 HyFormer와 미정 2개다. 행동 task는 단일 시점 baseline으로 실험한다. END는 두 종류 모두로 실험해, 같은 예측 행·split·지표에서 시퀀스 입력이 있을 때와 단일 시점 정보만 있을 때의 차이를 비교한다.

KuaiSAR 원본에서는 Share 컬럼명이 `forward`이므로 코드와 설정에서도 같은 이름을 사용한다.

### END 30 라벨

- **활동 이벤트**: 추천 묶음(`rec_inter`의 `(user_id, timestamp)`, 같은 요청에 함께 노출된 행)과 검색 세션(`src_inter`의 `(user_id, search_session_id)`, 시각은 `search_session_timestamp`의 최솟값).
- **다음 활동**: 노출이 속한 묶음의 시각보다 **이후 시각**인 같은 사용자의 추천 묶음 또는 검색 세션 중 가장 가까운 것. 같은 묶음의 다른 행은 다음 활동이 아니다.
- **라벨**: 다음 활동까지 1,800초 초과면 1, 이하면 0. 다음 활동이 없으면 관측 종료 시각(R·S 전체의 마지막 시각)까지 1,800초 초과로 남았을 때 1, 아니면 `NULL`로 두고 학습과 평가에서 제외한다.
- 같은 묶음의 행은 같은 라벨을 갖는다. `src_inter`는 라벨 계산과 sequence 입력(이벤트 테이블)에만 쓰고 정적 입력 feature에는 넣지 않는다.
- 정의 결정 과정과 데이터 관측 우려사항은 [docs/END30_REDEFINITION.md](docs/END30_REDEFINITION.md)에 정리했다.
- `end_30m` sequence baseline 작업 방법은 [docs/SEQUENCE_BASELINE_GUIDE.md](docs/SEQUENCE_BASELINE_GUIDE.md)에 정리했다.

## 실험 행렬

| 축 | 조건 |
|---|---|
| Task | `like`, `search`, `follow`, `forward`, `end_30m` |
| Dataset regime | `original`, `sampled_1_10` (END는 `original`만) |
| Model | 단일 시점: DeepFM, DCNv2, 미정 1개 / sequence: HyFormer, 미정 2개 |
| Loss | BCEWithLogitsLoss |
| Metric | AUC (primary), LogLoss (secondary) |
| Split | 전역 event time 기준 80/10/10 |

기존에 `HyFormer`로 표기했던 정적 field-token Transformer는 실제 KDD sequence HyFormer와 구분하기 위해 `FieldTransformer`(`field_transformer`)로 이름을 바로잡았다. `src/kuaisar_xtr/model/hyformer.py`에는 KDD 구현과 동일한 `PCVRHyFormer`가 있으며, sequence domain 전처리와 `ModelInput` 연결이 확정되기 전까지 기존 4인 assignment matrix에는 포함하지 않는다.

`duration_ms`, `playing_time`은 노출 후 관측되는 값이라 정적 입력 feature에서 제외한다. 과거 노출의 값은 `events/` 이벤트 테이블에 남겨 sequence 입력으로 쓸 수 있다.

## 1. 설치

Python 3.10 이상을 사용한다.

```bash
cd /home/hun/KuaiSAR_DL
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

CUDA 환경에서는 시스템 CUDA에 맞는 PyTorch를 먼저 설치한 뒤 위 명령을 실행하는 것을 권장한다.
`run.sh`는 저장소의 `.venv`가 있으면 자동 사용하고, 팀 공유를 위해 group-writable 결과를 생성한다.

## 2. 원본 데이터 배치

공식 Zenodo 배포본(압축 약 806MB, 해제 약 3.5GB)은 아래 명령으로 내려받는다. resume 가능한 다중 연결 다운로드와 공식 MD5 검증을 수행한다.

```bash
./run.sh download
```

그 결과 전체 KuaiSAR v2가 배치된다. 전처리는 `rec_inter.csv`, `src_inter.csv`, `user_features.csv`, `item_features.csv`를 사용하고 `social_network.csv`는 사용하지 않는다.

```text
data/raw/KuaiSAR_v2/
├── rec_inter.csv
├── user_features.csv
├── item_features.csv
├── src_inter.csv
└── social_network.csv
```

## 3. 데이터셋 생성

```bash
./run.sh prepare --raw-dir data/raw/KuaiSAR_v2 --output-dir data/processed
```

생성 결과:

```text
data/processed/
├── manifest.json                 # split, label 비율, vocab, sampling, END 정의, 이벤트 테이블 스키마
├── graphs/                      # train positive edge로만 만든 LightGCN graph (행동 4개)
│   ├── like.parquet
│   ├── search.parquet
│   ├── follow.parquet
│   └── forward.parquet
├── original/
│   ├── train.parquet            # feature 12개 + label 5개 + event_ts
│   ├── valid.parquet
│   └── test.parquet
├── sampled_1_10/
│   └── {task}/train.parquet      # task별 train negative만 최대 1:10
└── events/                      # 이벤트 테이블: 기간 분할 없는 전체 기록 (sequence 입력용)
    ├── rec_events.parquet       # 추천 노출 1행 = 1행, (user_id, event_ts) 순
    ├── search_events.parquet    # 검색 결과 1개 = 1행, (user_id, session_ts) 순
    └── user_offsets.parquet     # 사용자별 [start, end) 행 범위
```

`event_ts`(ms)는 입력 feature가 아니라 시퀀스를 자르는 기준 시각이다. sequence를 만들 때는 이벤트 테이블에서 같은 사용자의 기록 중 `event_ts`보다 **이전 시각**인 이벤트만 사용한다(추천은 `event_ts < 행의 event_ts`, 검색은 `session_ts < 행의 event_ts`). 같은 묶음의 노출은 포함하지 않는다. 컬럼 정의와 인코딩 규칙은 `manifest.json`의 `events` 항목에 있다.

`valid`와 `test`는 두 regime 모두 원본 분포를 공유한다. 따라서 sampling 효과를 실제 분포에서 공정하게 비교할 수 있다. 같은 seed에서는 hash-rank 기반으로 정확히 같은 표본을 만든다. user/item ID는 hash collision이 없는 contiguous ID로 변환하고, 나머지 categorical feature만 deterministic hash를 사용한다. item ID는 추천 item에 먼저 `1..num_rec_items`를 매기고 검색 결과에만 나온 item을 그 뒤에 붙인다. 정적 feature의 item vocab은 추천 item 수 그대로이고, 이벤트 테이블은 확장된 vocab(`events.vocab_sizes.item_id`)을 쓴다.

기존 출력 덮어쓰기가 필요할 때만 `--overwrite`를 명시한다.

## 4. 단일 실험

```bash
python scripts/run_experiment.py \
  --config configs/member1_like.json \
  --model deepfm --task like --regime sampled_1_10 --device cuda:0
```

각 run은 `runs/{model}__{task}__{regime}__seed{seed}/`에 다음을 남긴다.

- `config.json`: 실제 사용 설정
- `history.json`: epoch별 train loss, validation AUC/LogLoss
- `best.pt`: validation AUC 기준 best checkpoint와 feature spec
- `metrics.json`: test 결과와 실행 시간

빠른 동작 확인은 `--max-train-steps 2`를 추가한다.

## 5. 4인 분할 실행

각 담당자는 행동 task 하나를 맡는다.
행동 task config는 현재 이전 구성대로 LightGCN, DeepFM, DCNv2, FieldTransformer를 original/sampled 조건에서 실행한다(`4 × 2 = 8 runs`). 세 번째 단일 시점 baseline이 정해지면 config를 맞춘다.
Share task의 원본 컬럼명과 내부 key는 `forward`다.

| 담당 | 담당 Task | 실행 명령 |
|---|---|---|
| Member 1 | Like (`like`) | `CUDA_VISIBLE_DEVICES=0 ./run.sh member1 --device cuda:0 --resume` |
| Member 2 | Search (`search`) | `CUDA_VISIBLE_DEVICES=1 ./run.sh member2 --device cuda:0 --resume` |
| Member 3 | Follow (`follow`) | `CUDA_VISIBLE_DEVICES=2 ./run.sh member3 --device cuda:0 --resume` |
| Member 4 | Share (`forward`) | `CUDA_VISIBLE_DEVICES=3 ./run.sh member4 --device cuda:0 --resume` |

END 30은 아래 명령으로 실행한다. `configs/end_30m.json`에 따라 단일 시점 baseline(DeepFM, DCNv2)으로 `end_30m`을 `original` 조건에서 돌린다. sequence baseline은 입력 연결 후 config에 추가한다.

```bash
CUDA_VISIBLE_DEVICES=0 ./run.sh end30 --device cuda:0 --resume
```

baseline별 담당 분할은 없다.

`--resume`은 이미 `metrics.json`이 있는 run을 건너뛴다. 공유 스토리지에서는 각자 별도 branch/worktree를 쓰고 `runs/`는 Git에 올리지 않는다. 완료 후 결과만 집계한다.

```bash
./run.sh aggregate --runs-dir runs --output runs/summary.csv
```

이 명령은 개별 run 표 `summary.csv`와 seed 평균/표준편차 표 `summary_aggregate.csv`를 함께 만든다.

## 6. 테스트

```bash
python -m pytest -q
```

테스트는 네 모델의 forward/backward, nullable END 처리, sampled path 분리, synthetic KuaiSAR CSV → Parquet → 1 epoch 학습까지 확인한다.

## 구조

```text
configs/                 # 행동 task별 config(member1~4), END 30 config(end_30m)
docs/                    # 실험 규약과 협업 기준
reports/                 # 기존 EDA/분석 산출물
scripts/                 # prepare, single run, assignment, aggregate CLI
src/kuaisar_xtr/
├── prepare.py           # join, END, temporal split, sampling, train graph, history tables
├── data.py              # row-group streaming loader, graph loader
├── models.py            # LightGCN propagation + three context baselines
├── trainer.py           # early stop, checkpoint, AUC/LogLoss
└── config.py            # serializable experiment config
tests/
```

### LightGCN graph 정의

LightGCN은 ID dot-product만 사용하는 대체 구현이 아니라 정규화된 user-item bipartite graph에서 기본 2-layer propagation을 수행한다. layer 0과 각 propagation layer embedding의 평균을 user/item 표현으로 사용하고 dot product logit을 BCE로 학습한다.

- graph는 전체 데이터가 아니라 **train split의 positive action edge**로만 만든다.
- Like는 like graph, Search는 search graph를 쓰며 Follow와 Share도 같은 규칙을 적용한다. `end_30m`은 대응하는 행동이 없어 graph가 없다. LightGCN을 END에 쓰려면 graph 정의를 따로 정해야 한다.
- validation/test interaction은 graph를 갱신하지 않는다.
- LightGCN은 user/item ID만 사용하는 graph CF baseline이고, DeepFM/DCNv2/FieldTransformer는 공통 categorical context를 사용한다. KDD 구조의 HyFormer는 정적 context와 별도로 sequence 입력을 요구한다.

기본은 `lightgcn_layers=2`, LightGCN 전용 row batch는 `lightgcn_batch_size=65536`이다. graph 전파 메모리가 부족하면 담당 config에서 LightGCN batch size만 낮추고 기록한다.
