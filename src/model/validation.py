"""
validation.py  --  measure how good the model is on films it was NOT trained on.

SUMMARY:
  validate(model, device) returns recall@10 on a fixed validation pool:
    - queries: validation queries (data/processed/val.jsonl; their films never appear in training)
    - films:   the validation queries' correct films + random distractor films, up to POOL_SIZE total.
               Distractors exclude films seen in training, so every film in the pool is unseen.
  For each query we encode it, score every pool film (dot product = cosine), and check whether the
  correct film is in the top 10. recall@10 = fraction of queries where it is.
  The pool and query subset are fixed (seeded), so numbers are comparable across epochs and runs.
  train.py calls this once per epoch for early stopping / picking the best checkpoint.

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.
"""
import random

import torch

from src.data_io import PROCESSED, load_catalog, read_jsonl
from src.model.encoder import tokenize

POOL_SIZE = 20000     # films searched over (the real catalog has 178k; this is a faster stand-in)
MAX_QUERIES = 2000    # validation queries used (keeps each epoch's check fast)
MAX_Q, MAX_D = 128, 256
ENCODE_BATCH = 128    # texts encoded at once (no gradients, so memory is small)

_cache = {}           # build the pool once, reuse every epoch


def _build_pool():
    catalog = load_catalog()
    id_of = {film["title"]: i for i, film in enumerate(catalog)}
    rng = random.Random(0)                                            # fixed seed -> same pool every time

    val = read_jsonl(f"{PROCESSED}/val.jsonl")
    rng.shuffle(val)
    val = val[:MAX_QUERIES]
    gold_ids = [id_of[row["film_title"]] for row in val]

    train_films = {id_of[row["film_title"]] for row in read_jsonl(f"{PROCESSED}/train.jsonl")}
    keep = set(gold_ids)                                              # correct films must be in the pool
    candidates = [i for i in range(len(catalog)) if i not in train_films and i not in keep]
    rng.shuffle(candidates)
    pool = sorted(keep) + candidates[: max(0, POOL_SIZE - len(keep))]  # correct films + distractors

    texts = [catalog[i].get("text") or catalog[i]["title"] for i in pool]
    row_of = {film_id: r for r, film_id in enumerate(pool)}           # film id -> row in the pool matrix
    return {
        "queries": [row["query"] for row in val],
        "gold_rows": torch.tensor([row_of[g] for g in gold_ids]),     # (Q,) pool row of each correct film
        "texts": texts,
    }


@torch.no_grad()                                                       # no gradients: faster, less memory
def _encode(model, texts, max_len, device):
    out = []
    for start in range(0, len(texts), ENCODE_BATCH):
        batch = tokenize(texts[start:start + ENCODE_BATCH], max_len)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            out.append(model(batch).float())                           # (batch, 256) unit vectors
    return torch.cat(out)                                              # (N, 256)


def validate(model, device):
    """Returns recall@10 (0..1) on the fixed validation pool. Leaves the model in eval mode."""
    if not _cache:
        _cache.update(_build_pool())
    model.eval()                                                       # eval mode: dropout off

    films = _encode(model, _cache["texts"], MAX_D, device)             # (pool, 256)
    queries = _encode(model, _cache["queries"], MAX_Q, device)         # (Q, 256)
    gold_rows = _cache["gold_rows"].to(device)                         # (Q,) pool row of each correct film

    scores = queries @ films.T                                         # (Q, pool) cosine score of every query vs every film
    top10 = scores.topk(10, dim=1).indices                             # (Q, 10) the 10 best film rows per query
    hit = (top10 == gold_rows[:, None]).any(dim=1)                     # True if the correct film is among them
    return hit.float().mean().item()                                   # fraction of queries that hit = recall@10
