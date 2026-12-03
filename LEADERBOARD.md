# KuaiSAR XTR Leaderboard

- Models: Wide & Deep, DeepFM, DCNv2, DIN, DIEN, HyFormer
- Tasks: Like, Search, Follow, Share, END30
- Like, Search, Follow, Share: `original`, `sampled_1_10`
- END30: `original`
- Eval Metric: A higher Test AUC and a lower Test LogLoss are better.
- Like test rows: 1,460,572
- Search test rows: 1,460,572
- Follow test rows: 1,460,572
- Share test rows: 1,460,572
- END30 test rows: 1,458,991

## Original Dataset

Sort by Test AUC.

| Rank | Model | Task | Valid AUC | Test AUC | Test LogLoss | Epochs |
|---:|---|---|---:|---:|---:|---:|
| 1 | HyFormer | Search | 0.884166 | 0.876662 | 0.021610 | 4 |
| 2 | DIEN | Search | 0.882341 | 0.873202 | 0.020208 | 4 |
| 3 | DCNv2 | Search | 0.861861 | 0.854733 | 0.021268 | 4 |
| 4 | Wide & Deep | Search | 0.857818 | 0.849870 | 0.021284 | 4 |
| 5 | DeepFM | Search | 0.855184 | 0.849369 | 0.021292 | 4 |
| 6 | DIN | Search | 0.850090 | 0.836231 | 0.022683 | 4 |
| 1 | DCNv2 | Share | 0.836723 | 0.839033 | 0.015662 | 4 |
| 2 | Wide & Deep | Share | 0.832824 | 0.833055 | 0.015803 | 4 |
| 3 | DeepFM | Share | 0.831343 | 0.831710 | 0.015789 | 4 |

## Sampled 1:10 Dataset

Sort by Test AUC.

| Rank | Model | Task | Valid AUC | Test AUC | Test LogLoss | Epochs |
|---:|---|---|---:|---:|---:|---:|
| 1 | DIEN | Search | 0.884864 | 0.879550 | 0.110484 | 4 |
| 2 | HyFormer | Search | 0.869153 | 0.861057 | 0.098489 | 5 |
| 3 | DIN | Search | 0.869363 | 0.856825 | 0.112695 | 4 |
| 4 | DCNv2 | Search | 0.857309 | 0.849557 | 0.089579 | 4 |
| 5 | Wide & Deep | Search | 0.855531 | 0.846292 | 0.090090 | 4 |
| 6 | DeepFM | Search | 0.853863 | 0.844646 | 0.088377 | 4 |
| 1 | DCNv2 | Share | 0.838922 | 0.840272 | 0.077974 | 4 |
| 2 | Wide & Deep | Share | 0.836198 | 0.834961 | 0.097239 | 4 |
| 3 | DeepFM | Share | 0.833017 | 0.832261 | 0.078411 | 4 |

## END30 — Original

| Rank | Model | Task | Valid AUC | Test AUC | Test LogLoss | Epochs |
|---:|---|---|---:|---:|---:|---:|
| 1 | DCNv2 | END30 | 0.666668 | 0.668047 | 0.245322 | 4 |
| 2 | DeepFM | END30 | 0.668467 | 0.662240 | 0.243535 | 4 |
| 3 | Wide & Deep | END30 | 0.665564 | 0.660809 | 0.243245 | 4 |
| 4 | HyFormer | END30 | 0.557307 | 0.562817 | 1.219076 | 4 |
| 5 | DIEN | END30 | 0.565817 | 0.552948 | 0.504023 | 4 |
| 6 | DIN | END30 | 0.535985 | 0.506518 | 0.626607 | 4 |

## Best results by task

| Task / regime | Best Test AUC | Best Test LogLoss |
|---|---|---|
| Like / Original |  | |
| Like / Sampled 1:10 |  |  |
| Search / Original | HyFormer, 0.876662 | DIEN, 0.020208 |
| Search / Sampled 1:10 | DIEN, 0.879550 | DeepFM, 0.088377 |
| Follow / Original | | |
| Follow / Sampled 1:10 | | |
| Share / Original | DCNv2, 0.839033 | DCNv2, 0.015662 |
| Share / Sampled 1:10 | DCNv2, 0.840272 | DCNv2, 0.077974 |
| END30 Original | DCNv2, 0.668047 | Wide & Deep, 0.243245 |

