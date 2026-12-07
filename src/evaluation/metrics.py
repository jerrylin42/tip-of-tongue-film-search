"""
metrics.py  --  turns "where did the correct film land in the ranking?" into scores.

SUMMARY
  A ranker returns, for each query, a list of films from best guess to worst. For each query we look at the
  RANK of the correct film: 1 = first place, 2 = second, ... or None if it is not in the returned list.
  From the ranks of all queries we compute:
    recall@k : the share of queries whose correct film is in the top k  (we report k = 1, 10, 100)
    mrr      : the average of 1/rank (first place = 1, second = 0.5, tenth = 0.1, missing = 0)
    ndcg@10  : like mrr but only the top 10 count, with a gentler discount: 1 / log2(rank + 1).
               (With exactly one correct film per query, NDCG reduces to this formula.)

Acts as a helper file called by evaluate.py to compute metrics!!!

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.

"""
import math


def recall_at_k(ranks, k):
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks):
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def ndcg_at_10(ranks):
    return sum(1 / math.log2(r + 1) for r in ranks if r is not None and r <= 10) / len(ranks)


def summarize(ranks):
    """All the scores for one system, as one dict (this is what becomes a row in results.csv)."""
    return {
        "recall@1": recall_at_k(ranks, 1),
        "recall@10": recall_at_k(ranks, 10),
        "recall@100": recall_at_k(ranks, 100),
        "mrr": mrr(ranks),
        "ndcg@10": ndcg_at_10(ranks),
    }

