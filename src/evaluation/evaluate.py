"""
evaluate.py  --  scores any ranking system on the MS-ToT test queries, the same way every time.

SUMMARY
  One script scores every system (random, BM25, later the dense model, the hybrid, the fine-tuned model...).
  Using the same catalog, the same queries and the same metrics for all of them is what makes the comparison
  table a controlled experiment.

  For the chosen system it:
    1. asks it for its top DEPTH (1000) films for each of the 787 test queries (yields diff results by method),
    2. finds the rank of the correct film in each list (None if it is not in the 1000),
    3. computes recall@1/10/100, MRR and NDCG@10 (metrics.py),
    4. saves the scores as one row in results/results.csv (re-running a system replaces its row),
    5. saves every query's rank in results/per_query_<system>.csv (the error analysis uses this later).

  Run (from the project root):
      python3 -m src.evaluation.evaluate --system random|bm25|dense|hybrid|rerank [--run zeroshot|<checkpoint name>]
      e.g., python3 -m src.evaluation.evaluate --system bm25
            python3 -m src.evaluation.evaluate --system dense --run ft_lr5e5   (needs a GPU the first time: encodes the catalog)

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.

"""
import src.env_guard  # noqa: F401  (keep TensorFlow/JAX off the GPU; must come first)
import argparse
import csv
import os
import time

from src.data_io import load_catalog, load_test_queries
from src.evaluation.metrics import summarize

RESULTS = "results"
DEPTH = 1000  # how many films each system must return per query


def gold_rank(ranked, gold):
    """Position (1 = first) of the correct film in a ranked list of film ids, or None if absent."""
    return ranked.index(gold) + 1 if gold in ranked else None


def save_row(system, scores, n_queries, seconds):
    """Add or replace this system's row in results/results.csv."""
    path = f"{RESULTS}/results.csv"
    columns = ["system", "queries", "recall@1", "recall@10", "recall@100", "mrr", "ndcg@10", "seconds"]
    rows = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = {r["system"]: r for r in csv.DictReader(f)}
    rows[system] = {"system": system, "queries": n_queries, "seconds": round(seconds, 1),
                    **{k: round(v, 4) for k, v in scores.items()}}
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["random", "bm25", "dense", "hybrid", "rerank"])
    ap.add_argument("--run", default="zeroshot")   # dense/hybrid: 'zeroshot' or a checkpoint name, e.g. ft_lr5e5
    args = ap.parse_args()
    # results row / file name: random, bm25, dense_zeroshot, hybrid_ft_lr5e5, rerank_ft_lr5e5, ...
    system = args.system if args.system in ("random", "bm25") else f"{args.system}_{args.run}"

    catalog = load_catalog()
    tests = load_test_queries(catalog)
    queries = [t["query"] for t in tests]
    print(f"{len(catalog)} films, {len(tests)} test queries, system = {system}")

    start = time.time()
    if args.system == "random":  # the floor every real system must beat
        from src.retrieval.random_baseline import RandomRanker
        rankings = RandomRanker(catalog).search(queries, DEPTH)
    elif args.system == "bm25":
        from src.retrieval.bm25 import BM25Index
        rankings = BM25Index(catalog).search(queries, DEPTH)
    elif args.system == "dense":  # meaning-based search with the chosen model's saved film vectors
        from src.retrieval.dense import DenseIndex
        rankings = DenseIndex(catalog, args.run).search(queries, DEPTH)
    elif args.system == "hybrid":  # BM25 + dense merged with reciprocal rank fusion
        from src.retrieval.bm25 import BM25Index
        from src.retrieval.dense import DenseIndex
        from src.retrieval.fusion import HybridRanker
        rankings = HybridRanker(BM25Index(catalog), DenseIndex(catalog, args.run)).search(queries, DEPTH)
    elif args.system == "rerank":  # hybrid first (stage 1), then a cross-encoder re-sorts its top 30 (stage 2)
        from src.retrieval.bm25 import BM25Index
        from src.retrieval.dense import DenseIndex
        from src.retrieval.fusion import HybridRanker
        from src.retrieval.rerank import Reranker
        first_stage = HybridRanker(BM25Index(catalog), DenseIndex(catalog, args.run))
        rankings = Reranker(catalog, first_stage).search(queries, DEPTH)
    seconds = time.time() - start

    ranks = [gold_rank(ranked, t["gold"]) for ranked, t in zip(rankings, tests)]
    scores = summarize(ranks)

    os.makedirs(RESULTS, exist_ok=True)
    save_row(system, scores, len(tests), seconds)
    with open(f"{RESULTS}/per_query_{system}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "gold_title", "rank"])
        for t, r in zip(tests, ranks):
            writer.writerow([t["query_id"], t["gold_title"], "" if r is None else r])

    print(f"done in {seconds:.1f}s")
    for name, value in scores.items():
        print(f"  {name:11s} {value:.4f}")


if __name__ == "__main__":
    main()
