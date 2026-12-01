# Results

Test = AI Sweden's 120 starter test texts (evaluate.py). Starter-478 = the labelled starter train.jsonl, never used for training. Missed % = share of poor texts scored above 0.5.

| Date | Run | Base model | Head | Pooling | Train rows | Excluded | Test Spearman | Test ROC-AUC | Samples/min | Starter-478 Spearman | Starter-478 ROC-AUC | Missed % pronoun | Missed % preposition | Missed % missing/extra | Hardware | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-29 | baseline | AI-Sweden-Models/ModernBERT-large (frozen) + SVR | - | mean | 478 | - | 0.528 | 0.783 | 234 | n/a | n/a | n/a | n/a | n/a | CPU (laptop) | starter code; trained on the starter 478, so they can't be used to test it |
| 2026-11-30 | run1-cls | KB/bert-base-swedish-cased | sigmoid | cls | 42858 | - | 0.807 | 0.951 | 473 | 0.783 | 0.951 | 67 | 59 | 64 | NVIDIA GeForce RTX 5050 Laptop GPU | DaLAJ-GED + ScaLA-sv, 2 epochs, seed 42 |
| 2026-11-30 | run2-mean | KB/bert-base-swedish-cased | sigmoid | mean | 42858 | - | 0.821 | 0.968 | 894 | 0.776 | 0.950 | 71 | 59 | 64 | NVIDIA GeForce RTX 5050 Laptop GPU | - |
| 2026-11-30 | run3-max | KB/bert-base-swedish-cased | sigmoid | max | 42858 | - | 0.816 | 0.964 | 1072 | 0.772 | 0.946 | 71 | 71 | 64 | NVIDIA GeForce RTX 5050 Laptop GPU | - |
| 2026-11-30 | run4-mean-gen | KB/bert-base-swedish-cased | sigmoid | mean | 51564 | - | 0.826 | 0.974 | 743 | 0.786 | 0.964 | 17 | 35 | 45 | NVIDIA GeForce RTX 5050 Laptop GPU | +generated errors, av/från and sig fixes |
| 2026-11-30 | run5-mean-gen-fixed | KB/bert-base-swedish-cased | sigmoid | mean | 56239 | - | 0.826 | 0.976 | 843 | 0.774 | 0.958 | 17 | 24 | 36 | NVIDIA GeForce RTX 5050 Laptop GPU | 13,381 generated rows this time, as I was expecting |
