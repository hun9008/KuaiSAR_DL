# KuaiSAR XTR Leaderboard

- Models: Wide & Deep, DeepFM, DCNv2, DIN, DIEN, HyFormer
- Tasks: Like, Search, Follow, Share, END30
- Like, Search, Follow, Share: `original`, `sampled_1_10`
- END30: `original`
- Original results: mean over seeds 42, 43, 44 (`lr=0.001`, `eval_steps=500`)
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
| 1 | HyFormer | Like | 0.908914 | 0.908998 | 0.089469 | 4 |
| 2 | DIEN | Like | 0.906204 | 0.906643 | 0.089119 | 4 |
| 3 | DIN | Like | 0.904233 | 0.904423 | 0.090011 | 4 |
| 4 | DCNv2 | Like | 0.897056 | 0.896379 | 0.094432 | 4 |
| 5 | DeepFM | Like | 0.894361 | 0.893111 | 0.095501 | 4 |
| 6 | Wide & Deep | Like | 0.893873 | 0.892996 | 0.095863 | 4 |
| 1 | DIEN | Search | 0.884622 | 0.877114 | 0.020032 | 4 |
| 2 | HyFormer | Search | 0.885402 | 0.877050 | 0.021186 | 4 |
| 3 | DCNv2 | Search | 0.861548 | 0.855144 | 0.021090 | 4 |
| 4 | Wide & Deep | Search | 0.857101 | 0.851147 | 0.021498 | 4 |
| 5 | DeepFM | Search | 0.854623 | 0.847837 | 0.021265 | 4 |
| 6 | DIN | Search | 0.856638 | 0.847058 | 0.021503 | 4 |
| 1 | HyFormer | Follow | 0.892147 | 0.900932 | 0.021751 | 4 |
| 2 | DIEN | Follow | 0.888557 | 0.896328 | 0.021077 | 4 |
| 3 | DIN | Follow | 0.880134 | 0.888721 | 0.021547 | 4 |
| 4 | DCNv2 | Follow | 0.867961 | 0.875707 | 0.022612 | 4 |
| 5 | Wide & Deep | Follow | 0.865093 | 0.873476 | 0.022743 | 4 |
| 6 | DeepFM | Follow | 0.864480 | 0.871436 | 0.022885 | 4 |
| 1 | HyFormer | Share | 0.849512 | 0.849393 | 0.015412 | 4 |
| 2 | DIEN | Share | 0.847999 | 0.846187 | 0.015341 | 4 |
| 3 | DIN | Share | 0.841229 | 0.840724 | 0.015448 | 4 |
| 4 | DCNv2 | Share | 0.834587 | 0.838549 | 0.015723 | 4 |
| 5 | Wide & Deep | Share | 0.831488 | 0.836078 | 0.015760 | 4 |
| 6 | DeepFM | Share | 0.826753 | 0.831320 | 0.015916 | 4.33 |

## Sampled 1:10 Dataset

Sort by Test AUC.

| Rank | Model | Task | Valid AUC | Test AUC | Test LogLoss | Epochs |
|---:|---|---|---:|---:|---:|---:|
| 1 | HyFormer | Like | 0.908676 | 0.908980 | 0.106162 | 4 |
| 2 | DIEN | Like | 0.907706 | 0.907700 | 0.096655 | 4 |
| 3 | DIN | Like | 0.905559 | 0.905626 | 0.109120 | 4 |
| 4 | DCNv2 | Like | 0.897318 | 0.896694 | 0.123602 | 4 |
| 5 | Wide & Deep | Like | 0.893925 | 0.892898 | 0.119375 | 4 |
| 6 | DeepFM | Like | 0.893960 | 0.892396 | 0.123757 | 4 |
| 1 | DIEN | Search | 0.884864 | 0.879550 | 0.110484 | 4 |
| 2 | HyFormer | Search | 0.869153 | 0.861057 | 0.098489 | 5 |
| 3 | DIN | Search | 0.869363 | 0.856825 | 0.112695 | 4 |
| 4 | DCNv2 | Search | 0.857309 | 0.849557 | 0.089579 | 4 |
| 5 | Wide & Deep | Search | 0.855531 | 0.846292 | 0.090090 | 4 |
| 6 | DeepFM | Search | 0.853863 | 0.844646 | 0.088377 | 4 |
| 1 | DIEN | Follow | 0.891459 | 0.897505 | 0.077479 | 4 |
| 2 | DIN | Follow | 0.884340 | 0.890595 | 0.099245 | 4 |
| 3 | HyFormer | Follow | 0.864273 | 0.880071 | 0.047593 | 5 |
| 4 | DCNv2 | Follow | 0.871705 | 0.877724 | 0.086666 | 4 |
| 5 | DeepFM | Follow | 0.868256 | 0.875949 | 0.084151 | 4 |
| 6 | Wide & Deep | Follow | 0.868831 | 0.875145 | 0.084317 | 4 |
| 1 | DIN | Share | 0.846361 | 0.847148 | 0.082090 | 4 |
| 2 | DIEN | Share | 0.845624 | 0.844980 | 0.146974 | 4 |
| 3 | DCNv2 | Share | 0.837397 | 0.840075 | 0.084105 | 4 |
| 4 | Wide & Deep | Share | 0.834328 | 0.836485 | 0.094842 | 4 |
| 5 | DeepFM | Share | 0.830525 | 0.834166 | 0.088886 | 4 |
| 6 | HyFormer | Share | 0.824995 | 0.830751 | 0.096069 | 5 |

## END30 — Original

| Rank | Model | Task | Valid AUC | Test AUC | Test LogLoss | Epochs |
|---:|---|---|---:|---:|---:|---:|
| 1 | DCNv2 | END30 | 0.673493 | 0.668779 | 0.237156 | 4 |
| 2 | Wide & Deep | END30 | 0.669689 | 0.664199 | 0.237717 | 4 |
| 3 | DeepFM | END30 | 0.671271 | 0.661540 | 0.240402 | 4 |
| 4 | HyFormer | END30 | 0.649604 | 0.654617 | 0.320682 | 4 |
| 5 | DIEN | END30 | 0.648796 | 0.640312 | 0.245845 | 4 |
| 6 | DIN | END30 | 0.603400 | 0.604108 | 0.276791 | 4 |

## Best results by task

| Task / regime | Best Test AUC | Best Test LogLoss |
|---|---|---|
| Like / Original | HyFormer, 0.908998 | DIEN, 0.089119 |
| Like / Sampled 1:10 | HyFormer, 0.908980 | DIEN, 0.096655 |
| Search / Original | DIEN, 0.877114 | DIEN, 0.020032 |
| Search / Sampled 1:10 | DIEN, 0.879550 | DeepFM, 0.088377 |
| Follow / Original | HyFormer, 0.900932 | DIEN, 0.021077 |
| Follow / Sampled 1:10 | DIEN, 0.897505 | HyFormer, 0.047593 |
| Share / Original | HyFormer, 0.849393 | DIEN, 0.015341 |
| Share / Sampled 1:10 | DIN, 0.847148 | DIN, 0.082090 |
| END30 Original | DCNv2, 0.668779 | DCNv2, 0.237156 |

