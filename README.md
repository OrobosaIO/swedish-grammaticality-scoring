# Swedish Grammaticality Scoring

A model that reads Swedish text and returns a score from 0 to 1: well-formed Swedish scores high, text with grammatical errors scores low. Built for the AI Sweden master's thesis assignment.

- **Model:** `KB/bert-base-swedish-cased` (about 125M parameters), fine-tuned with mean pooling and a sigmoid head trained with binary cross-entropy on soft targets.
- **Data:** DaLAJ-GED (learner errors), ScaLA-sv (automatic word order and deletion errors) and about 13,000 rule-generated errors that target pronoun case, prepositions and missing or extra words.
- **Hugging Face model:** [`TheRealNaksu/swedish-grammaticality-kb-bert`](https://huggingface.co/TheRealNaksu/swedish-grammaticality-kb-bert)
- **Hugging Face dataset:** [`TheRealNaksu/swedish-grammaticality-data`](https://huggingface.co/datasets/TheRealNaksu/swedish-grammaticality-data)

## Results

Measured with the starter `evaluate.py` on its 120 test texts. Timing includes model loading.

| Model | Spearman | ROC-AUC | Samples/min | Hardware |
|---|---|---|---|---|
| Starter baseline (frozen ModernBERT-large + SVR) | 0.528 | 0.783 | 234 | laptop CPU |
| This model | 0.826 | 0.976 | 843 | NVIDIA GeForce RTX 5050 Laptop GPU |

The two speed numbers were measured on different hardware (CPU vs GPU), so they are not directly comparable.

All runs and settings are recorded in [results.md](results.md), with per-error-type breakdowns in [results_details.md](results_details.md).

## Quick start: score texts

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

Each input line is `{"id": ..., "text": "..."}` and each output line is `{"id": ..., "score": <float between 0 and 1>}`. The model downloads from the Hugging Face Hub on first use. It runs on a GPU if one is available, otherwise on the CPU.

To check the output format and score the starter test set:

```bash
python evaluate.py
```

## To  Reproduce training from scratch

All commands run from the repository root. Every random step uses seed 42, and each script rebuilds its output from its inputs, so running the steps again gives the same data.

**1. Install** (Python 3.13; see the first line of `requirements.txt`):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**2. Download DaLAJ-GED.** Get `dalaj-ged-superlim.zip` (DaLAJ-GED-Superlim 2.0) from Språkbanken Text: https://doi.org/10.23695/kxvz-tx42. Unzip it so that the files are in `data/raw/dalaj-ged-superlim/`:

```
data/raw/dalaj-ged-superlim/dalaj-ged-superlim_train.jsonl
data/raw/dalaj-ged-superlim/dalaj-ged-superlim_dev.jsonl
data/raw/dalaj-ged-superlim/dalaj-ged-superlim_test.jsonl
```

ScaLA-sv is downloaded automatically from the Hugging Face Hub (`alexandrainst/scala`) in the next step.

**3. Build the base dataset** (DaLAJ-GED + ScaLA-sv, written to `data/built/`):

```bash
python scripts/build_dataset.py --dalaj-dir data/raw/dalaj-ged-superlim
```

**4. Generate targeted errors** from the correct training sentences (written to `data/generated/`):

```bash
python scripts/generate_errors.py
```

**5. Rebuild with the generated rows added to the training split only:**

```bash
python scripts/build_dataset.py --dalaj-dir data/raw/dalaj-ged-superlim --generated data/generated/generated.jsonl
```

**6. Fine-tune**:

```bash
python scripts/finetune.py --pooling mean --out-dir models/final
```

If the GPU runs out of memory, use `--batch-size 16 --grad-accum 2`, which trains the same way with half the memory.

**7. Evaluate and record the run:**

```bash
python scripts/evaluate_and_log.py --model models/final --name final
```

`predict.py` loads the Hugging Face model by default. To use a local model instead, pass `--model models/final`.

## Repository structure

```
predict.py                  submission entry point: scores a JSONL file
scoring.py                  shared pooling and scoring logic (training and prediction)
evaluate.py                 starter evaluation script, unchanged
scripts/
  build_dataset.py          converts DaLAJ-GED, ScaLA-sv and generated rows into one format
  generate_errors.py        rule-based error generator
  finetune.py               fine-tunes the encoder
  evaluate_and_log.py       runs evaluate.py and the error analysis, appends to results.md
  error_analysis.py         per-error-type results on the labelled starter texts
  count_errors.py           counts error types in the starter data
  explore_scala.py          prints a summary of ScaLA-sv
  write_requirements.py     writes requirements.txt with pinned versions
baseline/                   the starter baseline (frozen ModernBERT-large + SVR)
data/                       starter data (train.jsonl, test.jsonl, test_labels.jsonl)
results.md                  one row per training run
results_details.md          per-error-type tables per run
```

## How it works

**Model.** The encoder reads the text and gives one vector per token. Mean pooling averages the vectors of the real tokens (padding is ignored) into one vector per text. A dropout layer and a linear layer turn that vector into one number (a logit), and a sigmoid turns the logit into a score between 0 and 1. Training uses binary cross-entropy with soft targets, so a text with one error is trained towards 0.4, not 0. The head and pooling choices are stored in the model's `config.json`, and `predict.py` reads them from there.

**Scores used as training targets:** correct text 0.95, one error 0.40, two errors 0.25, three or more errors 0.10, following the score scale of the starter data.

**Data.**

| Source | What it adds | License |
|---|---|---|
| DaLAJ-GED-Superlim 2.0 | real learner errors (morphology, syntax, spelling, word choice, punctuation) and correct sentences | CC BY 4.0 |
| ScaLA-sv | correct treebank sentences, and copies with two neighbouring words swapped or one word deleted | CC BY-SA 4.0 |
| Generated (`generate_errors.py`) | pronoun case, reflexives, prepositions, missing formal subject *det*, missing *sig*, extra *att*/*för*, and texts with 2 to 3 errors | derived from the sources above |

The official train, validation and test splits of both datasets are kept. Texts that appear in validation or test are removed from train, and generated errors are only made from training sentences, so no test text is seen in training.

## Acknowledgements

- Starter code and starter data by AI Sweden: https://github.com/nicher92/swedish_correctness_classifier. `evaluate.py` and the files in `data/` are unchanged from the starter repository.
- DaLAJ-GED: Volodina, E., Mohammed, Y. A., Berdicevskis, A., Bouma, G. and Öhman, J. (2023). *DaLAJ-GED: a dataset for Grammatical Error Detection tasks on Swedish.* NLP4CALL 2023.
- ScaLA: Nielsen, D. S. (2023). *ScandEval: A Benchmark for Scandinavian Natural Language Processing.* NoDaLiDa 2023.
- KB-BERT: National Library of Sweden (KBLab).
- Claude (Anthropic) was used as an AI assistant for parts of the implementation and for explanations. Design decisions, experiments and analysis are my own.