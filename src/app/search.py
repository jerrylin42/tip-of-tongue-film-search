"""
search.py  --  the whole search pipeline in one class, used by the web app.

SUMMARY
  SearchEngine is the system we evaluated, packaged for use: a film description goes in, the 10 best-matching
  films come out (with the time the search took). Inside, it is exactly the fine-tuned hybrid from the results table:
    1. BM25 (keyword search):  look up the query's words in the saved index and add up the stored scores.
    2. Dense (meaning search): turn the query into a vector with our fine-tuned model and compare it with the
                               saved vectors of all films.
    3. Fusion (RRF):           merge the two ranked lists into one.
  Everything slow was done ahead of time and is only LOADED here: the film vectors, the BM25 index and the model
  weights are downloaded by download_model.py. The only thing computed per search is ONE short query.
  The cross-encoder reranker from the experiments is deliberately NOT used: it made results worse (see the README).

  Usage:  engine = SearchEngine();  results, seconds = engine.search("a shark terrorizes a beach town")

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.
"""
import src.env_guard  # noqa: F401  (must come before torch/transformers: keeps TensorFlow/JAX off the GPU)

import os
import time

from src.data_io import PROCESSED, load_catalog
from src.retrieval.bm25 import INDEX_DIR, BM25Index
from src.retrieval.dense import CHECKPOINT_DIR, VECTOR_DIR, DenseIndex
from src.retrieval.fusion import HybridRanker

RUN = "ft_lr5e5"        # which trained model the app uses (the one validation picked)
TOP_K = 20              # films shown per search
SNIPPET_CHARS = 200     # how much of each film's text to show


def make_snippet(text):
    """The start of a film's text, cut at a word boundary, for display in the results table."""
    if not text:
        return "(no description available)"
    if len(text) <= SNIPPET_CHARS:
        return text
    return text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "..."


class SearchEngine:
    def __init__(self, run=RUN):
        # The files that must be downloaded first. Check up front so a missing file gives a clear message
        # instead of DenseIndex quietly starting to encode all 178k films (hours on a laptop CPU).
        needed = [f"{PROCESSED}/catalog.jsonl", f"{CHECKPOINT_DIR}/{run}.pt", f"{VECTOR_DIR}/{run}.npy"]
        missing = [path for path in needed if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(
                "Missing files: " + ", ".join(missing) + "\nRun these first (see SETUP.md):\n"
                "  python src/data_processing/download_data.py\n  python src/data_processing/download_model.py")
        if not os.path.exists(INDEX_DIR):
            print("BM25 index not found: building it now (a few minutes, done only once)...")

        self.catalog = load_catalog()                                   # the 178k films (title, year, text, ...)
        self.n_films = len(self.catalog)
        # the same classes used in evaluation, so the app IS the system we measured
        self.hybrid = HybridRanker(BM25Index(self.catalog), DenseIndex(self.catalog, run))
        self.search("warm up")                                          # first call is slower (lazy start-up); do it now

    def search(self, description, k=TOP_K):
        """Returns (results, seconds). results = the top-k films, best first, each a dict:
        rank, title, year, url (the Wikipedia article), snippet."""
        start = time.time()
        film_ids = self.hybrid.search([description], k)[0]              # search() takes a list of queries; we have one
        seconds = time.time() - start
        results = []
        for rank, film_id in enumerate(film_ids, start=1):
            film = self.catalog[film_id]                                # a film id is its position in the catalog
            results.append({
                "rank": rank,
                "title": film["title"],
                "year": film.get("year") or "",
                "url": f"https://en.wikipedia.org/?curid={film['pageid']}",   # opens the film's Wikipedia article
                "snippet": make_snippet(film.get("text")),
            })
        return results, seconds
