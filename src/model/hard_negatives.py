"""
hard_negatives.py  --  finds "look-alike" wrong films for every training query.

SUMMARY
  Training teaches the model to put a query close to its correct film and far from wrong films. Random wrong
  films are too easy to tell apart, so for each training query we also pick wrong films that LOOK like the answer:
  we run BM25 on the query, remove the correct film wherever it appears, and keep the next N_NEGATIVES (30) films.
  These are the "hard negatives". During training, each step picks one of a query's 30 at random.

  Output: data/processed/hard_negatives.json  -- a dict  { post_id: [30 film ids] }  (film id = position in the
  catalog, like everywhere else). Only the training queries get negatives; validation and test are scored by
  ranking films and need none.

  Running it takes a few minutes on a CPU, and the result is saved, so train.py can simply call
  load_hard_negatives(): it reads the file if it exists and builds it otherwise.
      python3 -m src.model.hard_negatives        (to build it by hand)

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.

"""
import json
import os

from src.data_io import PROCESSED, load_catalog, read_jsonl
from src.retrieval.bm25 import BM25Index

N_NEGATIVES = 30   # candidates kept per query
SEARCH_DEPTH = 50  # BM25 results to look through; leaves plenty even after the correct film is removed
PATH = f"{PROCESSED}/hard_negatives.json"


def mine():
    catalog = load_catalog()
    id_of = {film["title"]: i for i, film in enumerate(catalog)}
    train = read_jsonl(f"{PROCESSED}/train.jsonl")
    index = BM25Index(catalog)

    negatives = {}
    correct_in_top = 0  # how often BM25 itself ranked the correct film inside its top results
    for start in range(0, len(train), 2000):  # in chunks, so we can show progress
        chunk = train[start:start + 2000]
        results = index.search([p["query"] for p in chunk], SEARCH_DEPTH)
        for pair, ranked in zip(chunk, results):
            gold = id_of[pair["film_title"]]
            correct_in_top += gold in ranked
            negatives[pair["post_id"]] = [i for i in ranked if i != gold][:N_NEGATIVES]  # never the correct film
        print(f"  mined {min(start + 2000, len(train))} / {len(train)} queries")

    print(f"the correct film was inside BM25's top {SEARCH_DEPTH} for {correct_in_top / len(train):.0%} of queries "
          f"(it is removed from those lists)") #need to remove the correct film from hard negatives
    with open(PATH, "w") as f:
        json.dump(negatives, f)
    return negatives


def load_hard_negatives():
    if os.path.exists(PATH):
        with open(PATH) as f:
            return json.load(f)
    return mine()


if __name__ == "__main__":
    mine()
