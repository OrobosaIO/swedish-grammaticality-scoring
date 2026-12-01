
## run2-mean (2026-11-30)

Model folder: `models/mean`  
Settings: `{"model": "KB/bert-base-swedish-cased", "data_dir": "data/built", "out_dir": "models/mean", "epochs": 2, "lr": 2e-05, "batch_size": 32, "grad_accum": 1, "max_length": 128, "exclude_classes": [], "max_train_rows": null, "head": "sigmoid", "pooling": "mean", "seed": 42, "train_rows": 42858}`

| family               |   texts |   mean_score |   missed |   missed_% |
|:---------------------|--------:|-------------:|---------:|-----------:|
| missing / extra word |      11 |     0.70107  |        7 |         64 |
| pronoun              |      24 |     0.698165 |       17 |         71 |
| preposition          |      17 |     0.652074 |       10 |         59 |
| compound             |      15 |     0.569225 |        7 |         47 |
| verb form            |      52 |     0.52697  |       17 |         33 |
| plural               |      12 |     0.525866 |        4 |         33 |
| word order           |      52 |     0.524034 |       14 |         27 |
| agreement / gender   |      67 |     0.494341 |       14 |         21 |
| other                |      12 |     0.487173 |        3 |         25 |
| definiteness         |      31 |     0.477866 |        8 |         26 |

## run3-max (2026-11-30)

Model folder: `models/max`  
Settings: `{"model": "KB/bert-base-swedish-cased", "data_dir": "data/built", "out_dir": "models/max", "epochs": 2, "lr": 2e-05, "batch_size": 32, "grad_accum": 1, "max_length": 128, "exclude_classes": [], "max_train_rows": null, "head": "sigmoid", "pooling": "max", "seed": 42, "train_rows": 42858}`

| family               |   texts |   mean_score |   missed |   missed_% |
|:---------------------|--------:|-------------:|---------:|-----------:|
| missing / extra word |      11 |     0.693395 |        7 |         64 |
| pronoun              |      24 |     0.671994 |       17 |         71 |
| preposition          |      17 |     0.654492 |       12 |         71 |
| compound             |      15 |     0.561441 |        6 |         40 |
| plural               |      12 |     0.496907 |        3 |         25 |
| verb form            |      52 |     0.495331 |       15 |         29 |
| word order           |      52 |     0.492518 |       14 |         27 |
| agreement / gender   |      67 |     0.470291 |       16 |         24 |
| definiteness         |      31 |     0.467865 |        7 |         23 |
| other                |      12 |     0.462549 |        3 |         25 |

## run4-mean-gen (2026-11-30)

Model folder: `models/run4-mean-gen`  
Settings: `{"model": "KB/bert-base-swedish-cased", "data_dir": "data/built", "out_dir": "models/run4-mean-gen", "epochs": 2, "lr": 2e-05, "batch_size": 32, "grad_accum": 1, "max_length": 128, "exclude_classes": [], "max_train_rows": null, "head": "sigmoid", "pooling": "mean", "seed": 42, "train_rows": 51564}`

| family               |   texts |   mean_score |   missed |   missed_% |
|:---------------------|--------:|-------------:|---------:|-----------:|
| compound             |      15 |     0.617735 |        7 |         47 |
| missing / extra word |      11 |     0.611268 |        5 |         45 |
| preposition          |      17 |     0.526234 |        6 |         35 |
| verb form            |      52 |     0.515059 |       16 |         31 |
| word order           |      52 |     0.50879  |       13 |         25 |
| plural               |      12 |     0.507475 |        3 |         25 |
| agreement / gender   |      67 |     0.489646 |       18 |         27 |
| other                |      12 |     0.48301  |        3 |         25 |
| pronoun              |      24 |     0.459777 |        4 |         17 |
| definiteness         |      31 |     0.433031 |        5 |         16 |

## run5-mean-gen-fixed (2026-11-30)

Model folder: `models/run5-mean-gen-fixed`  
Settings: `{"model": "KB/bert-base-swedish-cased", "data_dir": "data/built", "out_dir": "models/run5-mean-gen-fixed", "epochs": 2, "lr": 2e-05, "batch_size": 32, "grad_accum": 1, "max_length": 128, "exclude_classes": [], "max_train_rows": null, "head": "sigmoid", "pooling": "mean", "seed": 42, "train_rows": 56239}`

| family               |   texts |   mean_score |   missed |   missed_% |
|:---------------------|--------:|-------------:|---------:|-----------:|
| missing / extra word |      11 |     0.562393 |        4 |         36 |
| compound             |      15 |     0.558479 |        6 |         40 |
| word order           |      52 |     0.513594 |       13 |         25 |
| verb form            |      52 |     0.512749 |       17 |         33 |
| plural               |      12 |     0.505484 |        3 |         25 |
| preposition          |      17 |     0.503562 |        4 |         24 |
| agreement / gender   |      67 |     0.469666 |       14 |         21 |
| other                |      12 |     0.461151 |        3 |         25 |
| pronoun              |      24 |     0.437218 |        4 |         17 |
| definiteness         |      31 |     0.427    |        6 |         19 |
