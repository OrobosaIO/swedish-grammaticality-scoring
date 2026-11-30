"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

Usage:
    python predict.py --input test.jsonl --output scores.jsonl
    python predict.py --input test.jsonl --output scores.jsonl --model path/or/hf-id
"""

import argparse
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "models/finetuned"  # later: your Hugging Face model ID
BATCH_SIZE = 64
MAX_LENGTH = 128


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
        logits = model(**enc).logits.float().squeeze(-1)
        if getattr(model.config, "score_head", "linear") == "sigmoid":
            out = torch.sigmoid(logits)   # always between 0 and 1
        else:
            out = logits.clamp(0, 1)      # linear head: clip to 0..1
        for i, s in zip(idx, out.tolist()):
            scores[i] = s
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    p.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    p.add_argument("--model", default=DEFAULT_MODEL)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model = model.to(device=device, dtype=dtype).eval()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    scores = score_texts([r["text"] for r in rows], tokenizer, model, device)

    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()
