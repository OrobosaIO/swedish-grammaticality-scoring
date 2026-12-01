"""Build one training dataset from DaLAJ-GED and ScaLA-sv.

Every row is written in the same format as AI Sweden's starter data,
plus a few extra columns that help us filter and analyse later:

    {"id": "dalaj-train-00012",
     "text": "...",
     "score": 0.4,            # 0.95 for correct text, lower for errors
     "label": "poor",         # "good" or "poor"
     "n_errors": 1,
     "error_class": "M",      # DaLAJ class (M, S, O, L, P) or ScaLA type
     "source": "dalaj-ged"}   # "dalaj-ged", "scala-sv" or "generated"

Output: data/built/train.jsonl, validation.jsonl, test.jsonl

Usage (from the repo root):
    python scripts/build_dataset.py --dalaj-dir path/to/dalaj-ged-superlim
    # optional: read ScaLA from local parquet files instead of Hugging Face
    python scripts/build_dataset.py --dalaj-dir ... --scala-dir path/to/parquet_folder
    # add rows from generate_errors.py to the TRAIN split only
    python scripts/build_dataset.py --dalaj-dir ... --generated data/generated/generated.jsonl
"""

import argparse
import glob
import json
import os

import pandas as pd

# ---------------------------------------------------------------------------
# Scores. AI Sweden's starter data gives good text about 0.95, one error
# about 0.4, two errors about 0.2 and three errors about 0.1. We copy that.
# ---------------------------------------------------------------------------
SCORE_GOOD = 0.95
SCORE_BY_N_ERRORS = {1: 0.40, 2: 0.25, 3: 0.10}

# DaLAJ error classes that are valid. Anything else ("", "TA BORT") is dropped.
DALAJ_CLASSES = {"M", "S", "O", "L", "P"}

# Map each source's split name to our split name
DALAJ_SPLITS = {"train": "train", "dev": "validation", "test": "test"}
SCALA_SPLITS = {"full_train": "train", "val": "validation", "test": "test"}
# ScaLA's small "train" file is skipped on purpose: about half of it
# overlaps with "full_train".


def score_for(n_errors: int) -> float:
    """Return the score for a text with n_errors errors (0 = correct)."""
    if n_errors == 0:
        return SCORE_GOOD
    return SCORE_BY_N_ERRORS[min(n_errors, 3)]


# ---------------------------------------------------------------------------
# DaLAJ-GED
# ---------------------------------------------------------------------------
def load_dalaj(dalaj_dir: str) -> pd.DataFrame:
    frames = []
    for src_split, our_split in DALAJ_SPLITS.items():
        path = os.path.join(dalaj_dir, f"dalaj-ged-superlim_{src_split}.jsonl")
        df = pd.read_json(path, lines=True)
        meta = pd.json_normalize(df["meta"])

        rows = []
        for i, (text, label, err) in enumerate(
            zip(df["sentence"], df["label"], meta["error_label"])
        ):
            if label == "correct":
                n_errors, error_class = 0, None
            else:
                # "M, O" means two error classes in one sentence
                classes = [c.strip() for c in str(err).split(",")]
                if not classes or not set(classes) <= DALAJ_CLASSES:
                    continue  # unknown or empty label, skip the row
                n_errors, error_class = len(classes), ",".join(classes)

            rows.append({
                "id": f"dalaj-{our_split}-{i:05d}",
                "text": text.strip(),
                "score": score_for(n_errors),
                "label": "good" if n_errors == 0 else "poor",
                "n_errors": n_errors,
                "error_class": error_class,
                "source": "dalaj-ged",
                "split": our_split,
            })
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# ScaLA-sv
# ---------------------------------------------------------------------------
def read_scala_split(src_split: str, scala_dir: str | None) -> pd.DataFrame:
    """Read one ScaLA split from a local folder or from Hugging Face."""
    if scala_dir:
        files = glob.glob(os.path.join(scala_dir, f"*{src_split}-*.parquet"))
        # "*train-*" would also match "full_train-*", so filter exactly
        files = [f for f in files
                 if os.path.basename(f).split("-0")[0].endswith(src_split)
                 and not (src_split == "train" and "full_train" in f)]
        return pd.read_parquet(files[0])

    from datasets import load_dataset
    ds = load_dataset("alexandrainst/scala",
                      data_files={src_split: f"sv/{src_split}-*.parquet"})
    return ds[src_split].to_pandas()


def load_scala(scala_dir: str | None) -> pd.DataFrame:
    frames = []
    for src_split, our_split in SCALA_SPLITS.items():
        df = read_scala_split(src_split, scala_dir)
        rows = []
        for i, (text, label, ctype) in enumerate(
            zip(df["text"], df["label"], df["corruption_type"])
        ):
            n_errors = 0 if label == "correct" else 1
            rows.append({
                "id": f"scala-{our_split}-{i:05d}",
                "text": text.strip(),
                "score": score_for(n_errors),
                "label": "good" if n_errors == 0 else "poor",
                "n_errors": n_errors,
                "error_class": None if n_errors == 0 else ctype,
                "source": "scala-sv",
                "split": our_split,
            })
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate texts.

    1. A text that appears in validation or test is removed from train,
       so the model is never tested on a sentence it trained on.
    2. Within each split, only the first copy of a text is kept.
    3. A text that has both labels (good in one place, poor in another)
       is ambiguous, so all its copies are removed.
    """
    held_out = set(df.loc[df["split"] != "train", "text"])
    df = df[~((df["split"] == "train") & df["text"].isin(held_out))]
    # Same text in validation and test: keep it only in test
    test_texts = set(df.loc[df["split"] == "test", "text"])
    df = df[~((df["split"] == "validation") & df["text"].isin(test_texts))]

    conflicting = df.groupby("text")["label"].nunique()
    conflicting = set(conflicting[conflicting > 1].index)
    df = df[~df["text"].isin(conflicting)]

    return df.drop_duplicates(subset=["split", "text"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dalaj-dir", required=True,
                        help="folder with the dalaj-ged-superlim_*.jsonl files")
    parser.add_argument("--scala-dir", default=None,
                        help="folder with ScaLA-sv parquet files (default: download)")
    parser.add_argument("--generated", default=None,
                        help="generated.jsonl from generate_errors.py (added to train only)")
    parser.add_argument("--out-dir", default="data/built")
    args = parser.parse_args()

    dalaj = load_dalaj(args.dalaj_dir)
    scala = load_scala(args.scala_dir)
    parts = [dalaj, scala]
    if args.generated:
        gen = pd.read_json(args.generated, lines=True)
        gen = gen.drop(columns=["original"], errors="ignore")
        gen["split"] = "train"  # generated rows never go to validation or test
        parts.append(gen)
        print(f"Adding {len(gen)} generated rows to train")
    df = pd.concat(parts, ignore_index=True)

    before = len(df)
    df = remove_duplicates(df)
    print(f"Loaded {before} rows, kept {len(df)} after removing duplicates\n")

    os.makedirs(args.out_dir, exist_ok=True)
    for split in ["train", "validation", "test"]:
        part = df[df["split"] == split].drop(columns="split")
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for row in part.to_dict(orient="records"):
                # pandas turns missing values into NaN, which is not valid
                # JSON. Write them as null instead.
                row = {k: (None if isinstance(v, float) and v != v else v)
                       for k, v in row.items()}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        # Short summary per split
        print(f"{split}: {len(part)} rows -> {path}")
        print(part.groupby(["source", "label"]).size().to_string(), "\n")


if __name__ == "__main__":
    main()
