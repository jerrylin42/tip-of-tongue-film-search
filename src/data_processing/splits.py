"""
splits.py  --  turns the matched Reddit pairs into the final train / validation files.

SUMMARY
  Input : data/processed/pairs_high.jsonl      (from tomt.py: query -> film pairs, high confidence)
          data/processed/pairs_medium.jsonl    (less certain pairs, only for the "clean vs noisy data" experiment)
          data/processed/mstot_queries.jsonl   (the MS-ToT TEST set, from mstot.py)
  Output: data/processed/train.jsonl           (training pairs)
          data/processed/val.jsonl             (validation pairs: films the model never trains on)
          data/processed/train_medium.jsonl    (EXTRA pairs, added to train.jsonl only in the noisy-data experiment)

  What it does, in order:
    1. Throw away every pair whose film is one of the MS-ToT test films (otherwise we would train on test answers).
    2. Throw away every pair whose query is a near-copy of an MS-ToT test query (a copied test question would leak
       the answer just as well, even if the film were matched differently).
    3. Keep at most CAP posts per film, so a few very popular films (one has 76 posts) do not dominate training.
    4. Split BY FILM: about 15% of the films go to validation and none of their posts are in train. This way the
       validation score measures "can it find a film it never trained on", which is also what the test set measures.


AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.

"""
import json
import random
import re
from collections import Counter

PROCESSED = "data/processed"
CAP = 10             # max posts kept per film
VAL_FRACTION = 0.15  # share of films held out for validation
SHINGLE = 8          # a "shingle" = 8 words in a row
MIN_SHARED = 10      # near copy = the two queries share at least this many shingles. One or two shared shingles
                     # is just boilerplate ("i can't for the life of me remember"): 1,900 pairs share one,
                     # but only ~1 pair shares 10+, which means a genuinely copied passage.
SEED = 42            # fixed so the split is the same every time you run this


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def shingles(text):
    """All runs of SHINGLE consecutive words in a text (lowercased, punctuation ignored)."""
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}


# ---------------------------------------------------------------------------------------------------------------
# Load everything, and collect what makes a pair "forbidden": a test film, or a near-copy of a test query.
# ---------------------------------------------------------------------------------------------------------------
high = read_jsonl(f"{PROCESSED}/pairs_high.jsonl")
medium = read_jsonl(f"{PROCESSED}/pairs_medium.jsonl")
tests = read_jsonl(f"{PROCESSED}/mstot_queries.jsonl")

test_films = {t["film_title"] for t in tests if t.get("film_title")}
test_shingles = set()
for t in tests:
    test_shingles |= shingles(t["query"])


def remove_test_overlap(pairs, name):
    """Steps 1 and 2: drop pairs about a test film, or whose query is a near-copy of a test query."""
    kept, dropped = [], Counter()
    for p in pairs:
        if p["film_title"] in test_films:
            dropped["test_film"] += 1
        elif len(shingles(p["query"]) & test_shingles) >= MIN_SHARED:
            dropped["near_copy_of_test_query"] += 1
        else:
            kept.append(p)
    print(f"{name}: {len(pairs)} pairs -> {len(kept)} after removing test overlap  (dropped: {dict(dropped)})")
    return kept


high = remove_test_overlap(high, "high")
medium = remove_test_overlap(medium, "medium")

# ---------------------------------------------------------------------------------------------------------------
# Step 3 (cap) and step 4 (split by film), on the high-confidence pairs.
# ---------------------------------------------------------------------------------------------------------------
rng = random.Random(SEED)

by_film = {}
for p in high:
    by_film.setdefault(p["film_title"], []).append(p)

films = sorted(by_film)  # sorted first, so the shuffle below is reproducible
rng.shuffle(films)
n_val = round(len(films) * VAL_FRACTION)
val_films = set(films[:n_val])

train, val = [], []
for film in sorted(by_film):
    posts = by_film[film]
    rng.shuffle(posts)  # which posts survive the cap is random, but fixed by SEED
    (val if film in val_films else train).extend(posts[:CAP])

# ---------------------------------------------------------------------------------------------------------------
# Medium-confidence extras (only used in the noisy-data experiment). They must never touch a validation film, and
# they respect the same CAP per film, counting the posts that train.jsonl already has for that film.
# ---------------------------------------------------------------------------------------------------------------
used = Counter(p["film_title"] for p in train)
train_medium = []
rng.shuffle(medium)
for p in medium:
    if p["film_title"] in val_films or used[p["film_title"]] >= CAP:
        continue
    used[p["film_title"]] += 1
    train_medium.append(p)

# ---------------------------------------------------------------------------------------------------------------
# Safety checks, then save.
# ---------------------------------------------------------------------------------------------------------------
train_films = {p["film_title"] for p in train}
assert not (train_films & val_films), "a film is in both train and validation"
assert not ((train_films | val_films | {p["film_title"] for p in train_medium}) & test_films), "a test film leaked"

write_jsonl(f"{PROCESSED}/train.jsonl", train)
write_jsonl(f"{PROCESSED}/val.jsonl", val)
write_jsonl(f"{PROCESSED}/train_medium.jsonl", train_medium)

print(f"\ntrain        : {len(train):6d} pairs, {len(train_films):6d} films")
print(f"val          : {len(val):6d} pairs, {len({p['film_title'] for p in val}):6d} films")
print(f"train_medium : {len(train_medium):6d} extra pairs (noisy-data experiment only)")
print(f"test (MS-ToT): {len(tests):6d} queries, {len(test_films)} films   <- never trained on")
