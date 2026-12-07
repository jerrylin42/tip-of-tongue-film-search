"""
random_baseline.py  --  the floor: ranks films in random order, ignoring the query completely.

SUMMARY
  A system that knows nothing. It should score about zero, so it (1) gives the comparison table a floor and
  (2) double-checks that the metrics are not inflated: if "random" ever scored well, the evaluation would be broken.
  It has the same interface as the real systems: RandomRanker(catalog).search(queries, k) returns one list
  of k film ids per query. The seed is fixed, so the "random" order is the same every run.

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.

"""
import random


class RandomRanker:
    def __init__(self, catalog, seed=0):
        self.n_films = len(catalog)
        self.rng = random.Random(seed)

    def search(self, queries, k=1000):
        """For each query string, k randomly chosen film ids (the query is not even looked at)."""
        return [self.rng.sample(range(self.n_films), k) for _ in queries]
