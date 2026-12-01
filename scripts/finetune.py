"""Fine-tune a Swedish encoder to score grammatical correctness (0 to 1).

How it works, in short:
  1. Load data/built/{train,validation}.jsonl (made by build_dataset.py).
  2. Put a regression head (one output number) on top of a pretrained
     encoder and train the whole model to predict the "score" column.
  3. After each epoch, measure Spearman and ROC-AUC on validation and keep
     the best epoch.
  4. Finally, score AI Sweden's starter test set (data/test.jsonl), which
     gives a number we can compare directly with the baseline.

Usage (from the repo root):
    python scripts/finetune.py
    python scripts/finetune.py --model AI-Sweden-Models/ModernBERT-large --batch-size 16
    python scripts/finetune.py --exclude-classes P        # train without punctuation errors
    python scripts/finetune.py --head linear              # comparison: linear head + MSE
    python scripts/finetune.py --pooling max --out-dir models/max

Two head designs (--head):
  sigmoid (default): the model outputs one raw number (a "logit"). Training
      uses binary cross-entropy with soft targets: the target is the score
      itself (e.g. 0.4), not just 0 or 1. At prediction time we apply a
      sigmoid, so every score is between 0 and 1 and the order is kept.
  linear: the raw number is the score. Training uses mean squared error and
      predict.py clips the output to 0..1. Clipping can create ties.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

# scoring.py lives in the repo root, one folder up from scripts/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scoring import HEADS, POOLINGS, forward_logits  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="KB/bert-base-swedish-cased",
                   help="pretrained encoder on the Hugging Face Hub")
    p.add_argument("--data-dir", default="data/built")
    p.add_argument("--out-dir", default="models/finetuned")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1,
                   help="increase if you lower --batch-size to save GPU memory")
    p.add_argument("--max-length", type=int, default=128,
                   help="texts longer than this many tokens are cut")
    p.add_argument("--exclude-classes", nargs="*", default=[],
                   help="error classes to drop from training, e.g. P")
    p.add_argument("--max-train-rows", type=int, default=None,
                   help="use only this many training rows (for quick tests)")
    p.add_argument("--head", choices=HEADS, default="sigmoid",
                   help="sigmoid + BCE (default) or linear + MSE")
    p.add_argument("--pooling", choices=POOLINGS, default="cls",
                   help="how token vectors become one vector (see scoring.py)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_split(path, exclude_classes=(), max_rows=None, seed=42):
    df = pd.read_json(path, lines=True)
    if exclude_classes:
        # error_class can be "M" or "L,S"; drop a row if any class is excluded
        bad = df["error_class"].fillna("").apply(
            lambda c: any(x in exclude_classes for x in c.split(",")))
        df = df[~bad]
    if max_rows:
        df = df.sample(n=min(max_rows, len(df)), random_state=seed)
    return df.reset_index(drop=True)


class TextDataset(torch.utils.data.Dataset):
    """Tokenizes texts once and returns them one by one to the Trainer."""

    def __init__(self, texts, scores, tokenizer, max_length):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.scores = list(scores)

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = float(self.scores[i])
        return item


class ScoreTrainer(Trainer):
    """A Trainer whose loss depends on the head design."""

    def __init__(self, *args, head="sigmoid", **kwargs):
        super().__init__(*args, **kwargs)
        self.head = head

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        targets = inputs.pop("labels").float()
        logits_2d = forward_logits(model, inputs)  # applies the chosen pooling
        logits = logits_2d.squeeze(-1).float()
        if self.head == "sigmoid":
            # BCE with logits = sigmoid + binary cross-entropy in one stable step.
            # Soft targets: a target of 0.4 pushes sigmoid(logit) towards 0.4.
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        else:
            loss = torch.nn.functional.mse_loss(logits, targets)
        # During evaluation the Trainer reads the predictions from "outputs"
        outputs = SequenceClassifierOutput(loss=loss, logits=logits_2d)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    """Spearman on the scores, and ROC-AUC on good (score > 0.6) vs poor.

    Both metrics only depend on the order of the predictions, and sigmoid
    keeps the order, so we can use the raw logits here directly.
    """
    preds, scores = eval_pred
    preds = np.asarray(preds).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    return {
        "spearman": spearmanr(scores, preds).correlation,
        "roc_auc": roc_auc_score(scores > 0.6, preds),
    }


def main():
    args = parse_args()
    set_seed(args.seed)  # sets Python, NumPy and PyTorch seeds

    train_df = load_split(os.path.join(args.data_dir, "train.jsonl"),
                          args.exclude_classes, args.max_train_rows, args.seed)
    val_df = load_split(os.path.join(args.data_dir, "validation.jsonl"))
    print(f"Train rows: {len(train_df)}  Validation rows: {len(val_df)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # num_labels=1 gives one output number per text. The loss is chosen in
    # ScoreTrainer below, depending on --head.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1, problem_type="regression")
    # Store the head design in config.json so predict.py knows whether to
    # apply a sigmoid or to clip.
    model.config.score_head = args.head
    model.config.score_pooling = args.pooling

    train_ds = TextDataset(train_df["text"], train_df["score"], tokenizer, args.max_length)
    val_ds = TextDataset(val_df["text"], val_df["score"], tokenizer, args.max_length)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    # Warm-up: raise the learning rate slowly over the first 6% of steps.
    # Computed by hand because newer transformers versions dropped warmup_ratio.
    steps_per_epoch = -(-len(train_ds) // (args.batch_size * args.grad_accum))
    warmup_steps = int(0.06 * steps_per_epoch * args.epochs)
    training_args = TrainingArguments(
        output_dir=os.path.join(args.out_dir, "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,       # keep the best epoch, not the last
        metric_for_best_model="spearman",
        bf16=use_bf16,                     # half precision: less memory, faster
        logging_steps=100,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = ScoreTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        head=args.head,
    )
    trainer.train()

    print("\nBest model on validation:", trainer.evaluate())
    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)

    # Save the settings next to the model so every run can be reproduced
    run_info = {**vars(args), "train_rows": len(train_df)}
    with open(os.path.join(args.out_dir, "train_args.json"), "w") as f:
        json.dump(run_info, f, indent=2)
    print(f"\nModel saved to {args.out_dir}")
    print(f"Next: python scripts/evaluate_and_log.py --model {args.out_dir} --name <run name>")


if __name__ == "__main__":
    main()
