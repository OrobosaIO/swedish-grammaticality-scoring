"""Generate grammatical errors in correct Swedish sentences.

Why: the first model missed pronoun-case, preposition and missing/extra-word
errors (see results.md). Our datasets have few examples of them, so we make
our own by breaking correct sentences in controlled ways.

How, step by step:
  1. Read the GOOD sentences from data/built/train.jsonl (train only, so
     validation and test stay untouched).
  2. Split each sentence into pieces: words, spaces and punctuation.
  3. Each rule below looks for a pattern. If it finds one, it breaks it.
  4. For each rule, pick --per-rule random sentences where it fits.
     Then make --multi extra texts with 2 or 3 errors from different rules.
  5. Save the new "poor" rows, plus a small file for checking them by hand.

The random choices use a fixed seed, so the output is the same every run.

Usage (from the repo root, after build_dataset.py):
    python scripts/generate_errors.py
    python scripts/generate_errors.py --per-rule 3000 --multi 3000
    python scripts/generate_errors.py --skip-rules preposition

Output:
    data/generated/generated.jsonl      new training rows
    data/generated/review_sample.tsv    50 random rows to check by hand
"""

import argparse
import json
import os
import random
import re

# Scores, the same scale as build_dataset.py
SCORE_BY_N_ERRORS = {1: 0.40, 2: 0.25, 3: 0.10}

# ---------------------------------------------------------------------------
# Word lists
# ---------------------------------------------------------------------------
OBJECT_TO_SUBJECT = {"mig": "jag", "dig": "du", "honom": "han",
                     "henne": "hon", "oss": "vi", "dem": "de"}
SUBJECT_TO_OBJECT = {v: k for k, v in OBJECT_TO_SUBJECT.items()}
PRONOUNS = set(OBJECT_TO_SUBJECT) | set(SUBJECT_TO_OBJECT) | {"man", "det", "den", "ni", "er"}

# Commonly confused prepositions. Each maps to its likely wrong partners.
PREPOSITION_SWAPS = {
    "på": ["i", "till"], "i": ["på"], "till": ["för", "på"],
    "för": ["till"], "om": ["på", "för"], "av": ["med"],
    "med": ["av"], "vid": ["på", "i"],
}

# Verbs that often follow a formal subject "det": "Det regnar", "Det finns"
FORMAL_DET_VERBS = {
    "finns", "fanns", "är", "var", "blir", "blev", "regnar", "regnade",
    "snöar", "snöade", "verkar", "verkade", "känns", "kändes", "går", "gick",
    "gäller", "gällde", "handlar", "handlade", "händer", "hände", "tar", "tog",
}
# Words after which "det" starts a clause: "om det regnar", "när det blir"
CLAUSE_STARTERS = {"om", "när", "att", "eftersom", "men", "och", "då", "fast", "medan"}

# Modal verbs never take "att" before the next verb: "kan simma", not "kan att simma"
MODALS = {"kan", "kunde", "vill", "ville", "måste", "ska", "skall", "skulle", "bör", "borde"}

# Nouns followed directly by "att": "förmågan att", not "förmågan för att"
NOUNS_BEFORE_ATT = {
    "förmågan", "möjligheten", "chansen", "viljan", "rätten", "beslutet",
    "försöket", "lusten", "modet", "risken", "planen", "målet", "uppgiften",
    "skyldigheten", "rädslan", "hoppet", "tanken", "idén", "ambitionen",
}

WORD = re.compile(r"\w+")


# ---------------------------------------------------------------------------
# Helpers for working on a sentence split into pieces
# ---------------------------------------------------------------------------
def split_pieces(text):
    """'Jag ringde henne.' -> ['Jag', ' ', 'ringde', ' ', 'henne', '.']"""
    return re.findall(r"\s+|\w+|[^\w\s]", text)


def word_positions(pieces):
    """Indexes of the pieces that are words."""
    return [i for i, p in enumerate(pieces) if WORD.fullmatch(p)]


def match_case(new, old):
    """Give the new word the same capital letter as the old one."""
    return new.capitalize() if old[:1].isupper() else new


def delete_word(pieces, i):
    """Remove the word at index i and the space before it (or after it)."""
    pieces = pieces[:]
    if i + 1 < len(pieces) and pieces[i + 1].isspace() and (i == 0 or not pieces[i - 1].isspace()):
        del pieces[i:i + 2]
    elif i > 0 and pieces[i - 1].isspace():
        del pieces[i - 1:i + 1]
    else:
        del pieces[i]
    return pieces


def is_first_word(pieces, i):
    return i == word_positions(pieces)[0]


# ---------------------------------------------------------------------------
# Rules. Each rule takes the pieces and a random generator, and returns the
# broken pieces, or None if the pattern is not in the sentence.
# ---------------------------------------------------------------------------
def rule_pronoun_case(pieces, rng):
    """Object pronoun -> subject form (ringde henne -> ringde hon), or a
    subject pronoun at the start -> object form (Hon gav -> Henne gav)."""
    options = []
    for i in word_positions(pieces):
        w = pieces[i].lower()
        if w in OBJECT_TO_SUBJECT and not is_first_word(pieces, i):
            options.append((i, OBJECT_TO_SUBJECT[w]))
        elif w in SUBJECT_TO_OBJECT and is_first_word(pieces, i):
            options.append((i, SUBJECT_TO_OBJECT[w]))
    if not options:
        return None
    i, new = rng.choice(options)
    pieces = pieces[:]
    pieces[i] = match_case(new, pieces[i])
    return pieces


# The learner error is to use the normal pronoun that matches the subject
# instead of the reflexive one: "De sålde deras hus" instead of "sitt hus",
# "Hon tog med henne paraplyet" instead of "sig". So the rule only fires when
# a subject pronoun (han, hon, de) comes earlier in the sentence, and uses
# the form that matches it. A random pronoun would often give valid Swedish
# with another meaning ("David lagar mat på hennes fritid").
REFLEXIVE_MATCH = {
    "han": {"sig": "honom", "sin": "hans", "sitt": "hans", "sina": "hans"},
    "hon": {"sig": "henne", "sin": "hennes", "sitt": "hennes", "sina": "hennes"},
    "de": {"sig": "dem", "sin": "deras", "sitt": "deras", "sina": "deras"},
}


def rule_reflexive(pieces, rng):
    """sig/sin/sitt/sina -> the pronoun matching the latest earlier subject
    pronoun: 'Hon tog med sig' -> 'Hon tog med henne'."""
    options, subject = [], None
    for i in word_positions(pieces):
        w = pieces[i].lower()
        if w in REFLEXIVE_MATCH:
            subject = w
        elif w in ("sig", "sin", "sitt", "sina") and subject:
            options.append((i, REFLEXIVE_MATCH[subject][w]))
    if not options:
        return None
    i, new = rng.choice(options)
    pieces = pieces[:]
    pieces[i] = match_case(new, pieces[i])
    return pieces


def rule_preposition(pieces, rng):
    """Swap a preposition for a commonly confused one (bra på -> bra i).
    Note: some swaps give valid Swedish with a different meaning."""
    options = [i for i in word_positions(pieces) if pieces[i].lower() in PREPOSITION_SWAPS]
    if not options:
        return None
    i = rng.choice(options)
    pieces = pieces[:]
    pieces[i] = match_case(rng.choice(PREPOSITION_SWAPS[pieces[i].lower()]), pieces[i])
    return pieces


def rule_missing_formal_det(pieces, rng):
    """Delete a formal subject 'det': 'Det regnar' -> 'Regnar',
    'om det regnar' -> 'om regnar'."""
    words = word_positions(pieces)
    options = []
    for k, i in enumerate(words[:-1]):
        if pieces[i].lower() != "det" or pieces[words[k + 1]].lower() not in FORMAL_DET_VERBS:
            continue
        if k == 0 or pieces[words[k - 1]].lower() in CLAUSE_STARTERS:
            options.append((i, words[k + 1], k == 0))
    if not options:
        return None
    i, next_i, at_start = rng.choice(options)
    pieces = pieces[:]
    if at_start:  # the verb now starts the sentence
        pieces[next_i] = pieces[next_i].capitalize()
    return delete_word(pieces, i)


def rule_missing_sig(pieces, rng):
    """Delete 'sig' after a verb: 'satte sig' -> 'satte'."""
    # Skip "sig" when deleting it can still give valid Swedish:
    # after "med" ("ta med sig" -> "ta med") or before a particle
    # ("ta sig fram" -> "ta fram", a different but valid verb).
    particles = {"fram", "upp", "ut", "in", "ner", "bort", "iväg", "hem", "tillbaka", "av", "på", "till"}
    words = word_positions(pieces)
    options = []
    for k, i in enumerate(words):
        if pieces[i].lower() != "sig" or k == 0:
            continue
        before = pieces[words[k - 1]].lower()
        after = pieces[words[k + 1]].lower() if k + 1 < len(words) else ""
        if before == "med" or after in particles:
            continue
        options.append(i)
    if not options:
        return None
    return delete_word(pieces, rng.choice(options))


def rule_extra_att(pieces, rng):
    """Insert 'att' after a modal verb: 'kan simma' -> 'kan att simma'.
    Skipped when a pronoun follows ('vill att du kommer' is correct)."""
    words = word_positions(pieces)
    options = [i for k, i in enumerate(words[:-1])
               if pieces[i].lower() in MODALS
               and pieces[words[k + 1]].lower() not in PRONOUNS | {"att"}]
    if not options:
        return None
    i = rng.choice(options)
    return pieces[:i + 1] + [" ", "att"] + pieces[i + 1:]


def rule_extra_for(pieces, rng):
    """Insert 'för' before 'att' after certain nouns:
    'förmågan att' -> 'förmågan för att'."""
    words = word_positions(pieces)
    options = [words[k + 1] for k, i in enumerate(words[:-1])
               if pieces[i].lower() in NOUNS_BEFORE_ATT and pieces[words[k + 1]].lower() == "att"]
    if not options:
        return None
    i = rng.choice(options)
    return pieces[:i] + ["för", " "] + pieces[i:]


RULES = {
    "pronoun_case": rule_pronoun_case,
    "reflexive": rule_reflexive,
    "preposition": rule_preposition,
    "missing_formal_det": rule_missing_formal_det,
    "missing_sig": rule_missing_sig,
    "extra_att": rule_extra_att,
    "extra_for": rule_extra_for,
}


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def apply_rules(text, rule_names, rng):
    """Apply several rules one after another. Returns None if any fails."""
    pieces = split_pieces(text)
    for name in rule_names:
        pieces = RULES[name](pieces, rng)
        if pieces is None:
            return None
    return "".join(pieces)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default="data/built/train.jsonl")
    p.add_argument("--out-dir", default="data/generated")
    p.add_argument("--per-rule", type=int, default=2500,
                   help="single-error texts per rule (fewer if the rule rarely fits)")
    p.add_argument("--multi", type=int, default=2000, help="texts with 2 or 3 errors")
    p.add_argument("--review", type=int, default=50, help="rows in the review file")
    p.add_argument("--skip-rules", nargs="*", default=[], choices=list(RULES),
                   help="rules to leave out, e.g. after the hand check")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rng = random.Random(args.seed)
    for name in args.skip_rules:
        del RULES[name]

    # 1. Good training sentences, and every text we already have
    with open(args.train, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    # Ignore rows made by an earlier run of this script, so running it again
    # gives the same output whether or not train.jsonl already has them.
    rows = [r for r in rows if r.get("source") != "generated"]
    good = sorted({r["text"] for r in rows if r["label"] == "good"})
    existing = {r["text"] for r in rows}
    print(f"Good training sentences: {len(good)}")

    # 2. Which sentences each rule can break
    fits = {name: [t for t in good if rule(split_pieces(t), random.Random(0)) is not None]
            for name, rule in RULES.items()}
    for name, texts in fits.items():
        print(f"  {name:20s} fits {len(texts):6d} sentences")

    out, seen = [], set(existing)

    def add(original, broken, rule_names):
        if broken is None or broken in seen or broken == original:
            return False
        seen.add(broken)
        n = len(rule_names)
        out.append({
            "id": f"gen-{len(out):05d}",
            "text": broken,
            "score": SCORE_BY_N_ERRORS[min(n, 3)],
            "label": "poor",
            "n_errors": n,
            "error_class": ",".join(rule_names),
            "source": "generated",
            "original": original,   # kept for checking; dropped when merged
        })
        return True

    # 3. Single errors: up to --per-rule per rule
    for name, texts in fits.items():
        made = 0
        for t in rng.sample(texts, len(texts)):
            if made >= args.per_rule:
                break
            made += add(t, apply_rules(t, [name], rng), [name])
        print(f"  {name:20s} made  {made:6d}")

    # 4. Multiple errors: 2 or 3 different rules on one sentence
    made, tries = 0, 0
    while made < args.multi and tries < args.multi * 50:
        tries += 1
        t = rng.choice(good)
        possible = [n for n, rule in RULES.items()
                    if rule(split_pieces(t), random.Random(0)) is not None]
        k = rng.choice([2, 2, 3])  # two errors twice as often as three
        if len(possible) < k:
            continue
        names = rng.sample(possible, k)
        made += add(t, apply_rules(t, names, rng), names)
    print(f"  {'multi-error':20s} made  {made:6d}")

    # 5. Save
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "generated.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(out)} rows to {path}")

    # Review file: fill in the last column with y (really wrong) or n (still correct)
    review_path = os.path.join(args.out_dir, "review_sample.tsv")
    with open(review_path, "w", encoding="utf-8") as f:
        f.write("rule\toriginal\tgenerated\tis_error (y/n)\n")
        for r in rng.sample(out, min(args.review, len(out))):
            f.write(f"{r['error_class']}\t{r['original']}\t{r['text']}\t\n")
    print(f"Saved {min(args.review, len(out))} rows to check by hand: {review_path}")


if __name__ == "__main__":
    main()