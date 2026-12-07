"""
bm25.py  --  keyword search over the film catalog (BM25), with no training.

SUMMARY
  BM25 is the classic search-engine formula. Every query word is scored by how RARE it is across all films
  (rare words like "submarine" count far more than "movie") and by how often it appears in a film's text
  (with diminishing returns, and long texts are not favoured). A film's score is the sum over the query's words.
  Words are lowercased, very common words ("the", "and") are dropped, and words are cut to their stems
  ("running" -> "run") so that small spelling differences still match.

  BM25 is used three times in this project:
    1. as a baseline row in the comparison table,
    2. as the keyword half of the hybrid system (fused with the dense model by RRF),
    3. to mine hard negatives for training (films that look like the answer but are not).

  Building the index over 178k films takes a few minutes, so it is built once and saved in
  data/processed/bm25_index/; every later run loads it in seconds. Delete that folder to rebuild.

  Usage:  index = BM25Index(catalog);  index.search(list_of_query_strings, k)  ->  one list of film ids per query

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.

"""
import os

import bm25s

try:
    import Stemmer  # PyStemmer: fast word stemming
    STEMMER = Stemmer.Stemmer("english")
except ImportError:  # works without it, just a little less forgiving
    STEMMER = None

INDEX_DIR = "data/processed/bm25_index"


class BM25Index:
    def __init__(self, catalog):
        if os.path.exists(INDEX_DIR):
            self.retriever = bm25s.BM25.load(INDEX_DIR)
            return
        # A film's searchable text is its plot or intro; the 1% of films with no text fall back to their title.
        docs = [film["text"] or film["title"] for film in catalog]
        print(f"building the BM25 index over {len(docs)} films (a few minutes, done only once)...")
        tokens = bm25s.tokenize(docs, stopwords="en", stemmer=STEMMER, show_progress=False)
        self.retriever = bm25s.BM25()
        self.retriever.index(tokens, show_progress=False)
        self.retriever.save(INDEX_DIR)

    def search(self, queries, k=1000):
        """For each query string, the ids (catalog positions) of its top-k films, best first."""
        tokens = bm25s.tokenize(queries, stopwords="en", stemmer=STEMMER, return_ids=False, show_progress=False)
        ids, _scores = self.retriever.retrieve(tokens, k=k, show_progress=False)
        return ids.tolist()
