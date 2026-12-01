"""Shared model logic, used by both training (scripts/finetune.py) and
prediction (predict.py), so a text is scored the same way in both.

The model is a standard Hugging Face AutoModelForSequenceClassification
with one output. Two extra settings are stored in its config.json:

  score_head     "sigmoid" or "linear"   (how a logit becomes a 0..1 score)
  score_pooling  "cls", "mean" or "max"  (how token vectors become one vector)

Pooling, step by step:
  The encoder gives one vector per token. The head needs one vector per
  text, so we "pool" the token vectors:
    cls   use the model's built-in path: the [CLS] vector goes through the
          pretrained pooler layer (dense + tanh). This is the default.
    mean  average of all real token vectors (padding is ignored).
    max   for each feature, the largest value over all real tokens.
          A grammar error is usually local, so max keeps a strong signal
          from one wrong token even in a long text.
  For mean and max, the pooled vector goes through the same dropout and
  final linear layer ("classifier") as cls, so the saved model keeps the
  standard Hugging Face format. Tested with BERT-style models.
"""

import torch

POOLINGS = ("cls", "mean", "max")
HEADS = ("sigmoid", "linear")


def pool(hidden: torch.Tensor, mask: torch.Tensor, pooling: str) -> torch.Tensor:
    """hidden: (batch, tokens, features), mask: (batch, tokens) -> (batch, features)."""
    mask = mask.unsqueeze(-1).to(hidden.dtype)  # 1 for real tokens, 0 for padding
    if pooling == "mean":
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
    if pooling == "max":
        # Give padding the lowest possible value so it never wins the max
        lowest = torch.finfo(hidden.dtype).min
        return hidden.masked_fill(mask == 0, lowest).max(1).values
    raise ValueError(f"unknown pooling: {pooling}")


def forward_logits(model, batch: dict) -> torch.Tensor:
    """Run the model and return one logit per text, shape (batch, 1)."""
    pooling = getattr(model.config, "score_pooling", "cls")
    if pooling == "cls":
        return model(**batch).logits

    hidden = model.base_model(**batch).last_hidden_state
    pooled = pool(hidden, batch["attention_mask"], pooling)
    if hasattr(model, "dropout"):
        pooled = model.dropout(pooled)
    return model.classifier(pooled)


def logits_to_scores(logits: torch.Tensor, model) -> torch.Tensor:
    """Turn logits into scores between 0 and 1."""
    logits = logits.float().squeeze(-1)
    if getattr(model.config, "score_head", "linear") == "sigmoid":
        return torch.sigmoid(logits)  # always between 0 and 1, keeps order
    return logits.clamp(0, 1)         # linear head: clip to 0..1