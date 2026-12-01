"""Evaluate a trained model and record the result in results.md.

What it does, step by step:
  1. Runs AI Sweden's evaluate.py with your model, exactly as they will
     (120 test texts, timed, including model loading).
  2. Runs the error analysis on the 478 labelled starter texts.
  3. Reads the training settings from <model>/train_args.json.
  4. Appends one row to results.md (the summary table), and the full
     error-family table to results_details.md.

Usage (from the repo root):
    python scripts/evaluate_and_log.py --model models/finetuned --name run1-cls
    python scripts/evaluate_and_log.py --model models/max --name run3-max --notes "max pooling"
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from error_analysis import analyse  # noqa: E402

RESULTS = "results.md"
DETAILS = "results_details.md"

# The three families the first model struggled with. Tracked in the summary
# so we can see whether the generator helps.
TRACKED = ["pronoun", "preposition", "missing / extra word"]

HEADER = (
    "# Results\n\n"
    "Test = AI Sweden's 120 starter test texts (evaluate.py). "
    "Starter-478 = the labelled starter train.jsonl, never used for training. "
    "Missed % = share of poor texts scored above 0.5.\n\n"
    "| Date | Run | Base model | Head | Pooling | Train rows | Excluded | "
    "Test Spearman | Test ROC-AUC | Samples/min | Starter-478 Spearman | "
    "Starter-478 ROC-AUC | Missed % pronoun | Missed % preposition | "
    "Missed % missing/extra | Hardware | Notes |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
)


def run_evaluate(model_dir):
    """Run evaluate.py with this model and return (spearman, auc, samples_per_min)."""
    env = {**os.environ, "SCORER_MODEL": model_dir}  # predict.py reads this
    result = subprocess.run([sys.executable, "evaluate.py"], env=env,
                            capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        sys.exit("evaluate.py failed, nothing was logged")

    # The last table row looks like: | 0.807 | 0.951 | 15.2 | 473 |
    rows = re.findall(r"^\|\s*([-\d.]+)\s*\|\s*([-\d.]+)\s*\|\s*([-\d.]+)\s*\|\s*([-\d.]+)\s*\|",
                      result.stdout, flags=re.M)
    spearman, auc, _, per_min = rows[-1]
    return spearman, auc, per_min


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/finetuned", help="trained model folder")
    p.add_argument("--name", required=True, help="short run name, e.g. run2-mean")
    p.add_argument("--notes", default="", help="anything worth remembering")
    args = p.parse_args()

    # 1. AI Sweden's evaluation
    spearman, auc, per_min = run_evaluate(args.model)

    # 2. Error analysis on the 478 starter texts
    _, summary, table = analyse(args.model)
    print(table.to_string(), "\n")
    missed = [f"{table.loc[f, 'missed_%']:.0f}" if f in table.index else "-"
              for f in TRACKED]

    # 3. Training settings
    info_path = os.path.join(args.model, "train_args.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    hardware = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # 4. Write
    row = [
        datetime.date.today().isoformat(), args.name,
        info.get("model", "?"), info.get("head", "?"), info.get("pooling", "cls"),
        str(info.get("train_rows", "?")),
        ",".join(info.get("exclude_classes", [])) or "-",
        spearman, auc, per_min,
        f"{summary['spearman']:.3f}", f"{summary['roc_auc']:.3f}",
        *missed, hardware, args.notes or "-",
    ]
    new_file = not os.path.exists(RESULTS)
    with open(RESULTS, "a", encoding="utf-8") as f:
        if new_file:
            f.write(HEADER)
        f.write("| " + " | ".join(row) + " |\n")

    with open(DETAILS, "a", encoding="utf-8") as f:
        f.write(f"\n## {args.name} ({row[0]})\n\n")
        f.write(f"Model folder: `{args.model}`  \n")
        f.write(f"Settings: `{json.dumps(info)}`\n\n")
        f.write(table.reset_index().to_markdown(index=False) + "\n")

    print(f"Logged '{args.name}' to {RESULTS} and {DETAILS}")


if __name__ == "__main__":
    main()
