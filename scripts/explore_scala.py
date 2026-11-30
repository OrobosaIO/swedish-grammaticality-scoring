"""Download the Swedish part of ScaLA from Hugging Face and summarise it.

Install once:
    pip install datasets pandas
Run from the repo root:
    python scripts/explore_scala.py
"""

from collections import Counter

from datasets import load_dataset

# The Swedish files live in the "sv" folder of the dataset repo.
# We name each split by hand. If we let Hugging Face guess, it treats
# "full_train" as part of "train" and merges the two files.
scala = load_dataset(
    "alexandrainst/scala",
    data_files={
        "full_train": "sv/full_train-*.parquet",
        "val": "sv/val-*.parquet",
        "test": "sv/test-*.parquet",
    },
)
print(scala)  # shows the splits and how many rows each has

train = scala["full_train"]
print("\nColumns:", train.column_names)

print("\nLabels:", Counter(train["label"]))
if "corruption_type" in train.column_names:
    print("Corruption types:", Counter(train["corruption_type"]))

print("\nFive examples:")
for row in train.select(range(5)):
    print(f"  [{row['label']}] {row['text']}")

# Sentence length in words, to compare with the starter data (median 8)
lengths = sorted(len(t.split()) for t in train["text"])
print("\nWords per text: min", lengths[0],
      "median", lengths[len(lengths) // 2],
      "max", lengths[-1])
