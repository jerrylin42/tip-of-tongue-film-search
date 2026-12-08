"""
fusion.py  --  combine two rankings into one (reciprocal rank fusion, "RRF") = the HYBRID system.

SUMMARY
  WHY: the two systems fail in different ways.
    - BM25 matches exact words. Great when the query names something that is also in the film text
      ("Tom Hanks", "submarine"), useless when the person describes the film in other words.
    - The dense model matches meaning. Great for paraphrases, but can miss a rare exact word.
  Each returns a ranked list of films. We want one list that benefits from both.

  THE PROBLEM WITH JUST ADDING SCORES: BM25 scores (like 14.2) and dense scores (like 0.63) are on completely
  different scales, so you can't add or average them fairly.

  RRF'S TRICK: ignore the scores and use only the RANK POSITIONS (1st, 2nd, 3rd...). Each list gives a film
      1 / (60 + rank)
  points. Rank 1 earns about 0.0164, rank 10 about 0.0143, rank 100 about 0.0063. A film's final score is the
  sum over the lists. Example: a film ranked #1 by BM25 and #3 by dense gets 1/61 + 1/63; a film that only ONE
  list ranks (e.g. #1 in BM25, missing from dense) gets just 1/61, so it is beaten by a film both lists like.
  Why 60? It is the standard constant typically used for hybrid ranking tasks. It stops the very top ranks from dominating,
  so a film that is good in BOTH lists beats one that is first in only one.

  Interface matches the other systems:  HybridRanker(bm25, dense).search(queries, k)
  returns one list of film ids per query, so evaluate.py scores it like everything else.

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.
"""
RRF_K = 60   # the "60" in 1 / (60 + rank)


def reciprocal_rank_fusion(rankings, k=1000):
    """Merge several ranked lists for ONE query.
    rankings: a list of lists of film ids, each best-first, e.g. [bm25_list, dense_list].
    Returns the k film ids with the highest combined RRF score, best first."""
    score = {}                                                    # film id -> points so far
    for ranked in rankings:                                       # one pass per system (BM25, then dense). Efficient way of calculating score. 
        for rank, film_id in enumerate(ranked, start=1):          # rank 1 = the system's top film
            score[film_id] = score.get(film_id, 0.0) + 1.0 / (RRF_K + rank)   # higher in the list = more points
    return sorted(score, key=score.get, reverse=True)[:k]        # most points first, keep the top k


class HybridRanker:
    def __init__(self, bm25, dense, depth=1000):
        # depth = how many films each system returns before merging (more depth = more films to combine)
        self.bm25, self.dense, self.depth = bm25, dense, depth

    def search(self, queries, k=1000):
        bm25_lists = self.bm25.search(queries, self.depth)        # the keyword system's ranking for every query
        dense_lists = self.dense.search(queries, self.depth)      # the meaning system's ranking for every query
        # for each query, merge its two lists into one
        return [reciprocal_rank_fusion([b, d], k) for b, d in zip(bm25_lists, dense_lists)]
