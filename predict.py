"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

Usage:
    python predict.py --input test.jsonl --output scores.jsonl
    python predict.py --input test.jsonl --output scores.jsonl --model path/or/hf-id

Which model is used (first match wins):
    1. --model
    2. the SCORER_MODEL environment variable (used by scripts/evaluate_and_log.py)
    3. DEFAULT_MODEL below
"""

import argparse
import json
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scoring import forward_logits, logits_to_scores

DEFAULT_MODEL = "TheRealNaksu/swedish-grammaticality-kb-bert"
BATCH_SIZE = 64
MAX_LENGTH = 128


def load_model(name_or_path, device):
    """Load tokenizer and model; use bfloat16 on GPU for speed."""
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(name_or_path)
    return tokenizer, model.to(device=device, dtype=dtype).eval()


@torch.inference_mode()
def score_texts(texts, tokenizer, model, device):
    # Sort texts by length so each batch holds texts of similar length.
    # This means less padding, which makes scoring faster.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)

    for start in range(0, len(order), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt").to(device)
        batch_scores = logits_to_scores(forward_logits(model, dict(enc)), model)
        for i, s in zip(idx, batch_scores.tolist()):
            scores[i] = s
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    p.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    p.add_argument("--model", default=os.environ.get("SCORER_MODEL", DEFAULT_MODEL))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = load_model(args.model, device)

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    scores = score_texts([r["text"] for r in rows], tokenizer, model, device)

    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()