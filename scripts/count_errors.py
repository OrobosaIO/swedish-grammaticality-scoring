"""Count the error types in the starter training data.

Run from the repo root:
    python scripts/count_errors.py
"""

import json
import re
from collections import Counter

PATH = "data/train.jsonl"

with open(PATH, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

errors_per_text = Counter()  # how many poor texts have 1, 2 or 3 errors
error_types = Counter()      # how often each error label appears

for row in rows:
    if row["label"] != "poor":
        continue
    # Several errors in one text are separated by ";"
    errors = [e.strip() for e in row["error"].split(";")]
    errors_per_text[len(errors)] += 1
    for e in errors:
        # Keep only the label, drop the example in brackets or quotes
        # e.g. "wrong verb form ('anställt' -> 'anställde')" -> "wrong verb form"
        label = re.split(r"[(']", e)[0].strip()
        error_types[label] += 1

print("Errors per poor text:", dict(errors_per_text))
print(f"Distinct error labels: {len(error_types)}\n")
for label, count in error_types.most_common():
    print(f"{count:4d}  {label}")