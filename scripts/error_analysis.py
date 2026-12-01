"""Show which kinds of errors the model catches and which it misses.

Uses the starter data/train.jsonl as a test set. Our model never
trained on it, and every poor text has an "error" field describing the
mistake, so we can group the results by error family.

Usage (from the repo root):
    python scripts/error_analysis.py
    python scripts/error_analysis.py --model models/linear --worst 15

Output:
  1. Overall Spearman and ROC-AUC on these 478 texts.
  2. Per error family: how many texts, the average score the model gave,
     and how many poor texts it scored above 0.5 ("missed").
  3. The poor texts the model scored highest, and the good texts it
     scored lowest. These are the most useful ones to read.
"""

import argparse
import json
import os
import sys

import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

# Reuse the loading and scoring code from predict.py, so the analysis
# scores texts exactly the same way as the submission does.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from predict import load_model, score_texts  # noqa: E402

# Keywords in the "error" field -> error family. The first match wins.
FAMILIES = [
    ("word order", ["order", "v2", "verb-second", "placement", "negation before"]),
    ("verb form", ["verb form", "participle", "tense", "supine", "infinitive"]),
    ("definiteness", ["definite"]),
    ("agreement / gender", ["agreement", "gender", "neuter", "en-word", "ett-word"]),
    ("plural", ["plural"]),
    ("pronoun", ["pronoun", "reflexive", "possessive", "subject form", "object form"]),
    ("preposition", ["preposition"]),
    ("compound", ["compound"]),
    ("missing / extra word", ["missing", "superfluous", "extra", "omitted"]),
]


def family_of(error: str) -> str:
    """Map an error description to an error family."""
    text = error.lower()
    for family, keywords in FAMILIES:
        if any(k in text for k in keywords):
            return family
    return "other"


def analyse(model_dir, data_path="data/train.jsonl"):
    """Score the labelled starter texts and summarise per error family.

    Returns (df, summary, table): df holds every text with its prediction,
    summary holds the overall numbers, table holds one row per family.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = load_model(model_dir, device)

    df = pd.read_json(data_path, lines=True)
    df["pred"] = score_texts(df["text"].tolist(), tokenizer, model, device)

    summary = {
        "texts": len(df),
        "spearman": spearmanr(df["score"], df["pred"]).correlation,
        "roc_auc": roc_auc_score(df["label"] == "good", df["pred"]),
        "good_mean": df.loc[df["label"] == "good", "pred"].mean(),
    }

    # Per error family. A text with two errors counts once per family.
    poor = df[df["label"] == "poor"].copy()
    poor["family"] = poor["error"].apply(
        lambda e: sorted({family_of(x) for x in e.split(";")}))
    poor = poor.explode("family")

    table = poor.groupby("family").agg(
        texts=("pred", "size"),
        mean_score=("pred", "mean"),
        missed=("pred", lambda s: int((s > 0.5).sum())),
    ).sort_values("mean_score", ascending=False)
    table["missed_%"] = (100 * table["missed"] / table["texts"]).round(0)
    return df, summary, table


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/finetuned")
    p.add_argument("--data", default="data/train.jsonl")
    p.add_argument("--worst", type=int, default=10, help="how many worst cases to show")
    args = p.parse_args()

    df, summary, table = analyse(args.model, args.data)

    # 1. Overall
    print(f"Texts: {summary['texts']}")
    print(f"Spearman: {summary['spearman']:.3f}")
    print(f"ROC-AUC:  {summary['roc_auc']:.3f}\n")

    # 2. Per error family
    print(f"Good texts: mean score {summary['good_mean']:.2f}")
    print("Poor texts by error family (higher mean score = harder for the model):")
    print(table.round(2).to_string(), "\n")

    # 3. Worst cases
    pd.set_option("display.max_colwidth", 110)
    pd.set_option("display.width", 200)
    worst_poor = df[df["label"] == "poor"].nlargest(args.worst, "pred")
    print(f"Poor texts the model scored HIGHEST (missed errors):")
    for _, r in worst_poor.iterrows():
        print(f"  {r['pred']:.2f}  {r['text']}\n        error: {r['error']}")

    worst_good = df[df["label"] == "good"].nsmallest(args.worst, "pred")
    print(f"\nGood texts the model scored LOWEST (false alarms):")
    for _, r in worst_good.iterrows():
        print(f"  {r['pred']:.2f}  {r['text']}")


if __name__ == "__main__":
    main()
