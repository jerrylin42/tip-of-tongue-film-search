"""
rerank.py  --  stage 2 of the pipeline: re-order the shortlist with a cross-encoder.

SUMMARY
  TWO STAGES, because accuracy and speed pull in opposite directions:
    Stage 1 (fast, wide):  our fine-tuned hybrid (BM25 + dense, merged by RRF) picks the best candidates out of
                           178k films. It is quick because every film was turned into a vector in advance and we do cosine product.
    Stage 2 (slow, careful): a cross-encoder re-scores only the top TOP_N (30) of those candidates and re-sorts them.

  WHAT IS A CROSS-ENCODER? Our dense model reads the query and each film SEPARATELY, squeezes each into a vector,
  and compares the vectors; the query never "sees" the film text. A cross-encoder reads the query and ONE film
  TOGETHER, as a single input ("<query> <film text>"), so every word of the description can look at every word of
  the plot. It outputs one number: how well this film matches this description. That makes it more accurate, but it
  must run once per (query, film) pair and nothing can be precomputed, so it is only feasible on a short list.

  The output of stage 1 is the input of stage 2: that is the "multi-stage pipeline".
  Limits: it can only re-order the shortlist (a correct film outside the top TOP_N cannot be rescued), and this
  cross-encoder was pretrained on web search (questions -> passages), not on films, and is NOT fine-tuned due to time and scope constraints.
  So it may help or hurt; the test set tells us. Films ranked below TOP_N keep their stage-1 order.

  Interface matches the other systems:  Reranker(catalog, first_stage).search(queries, k) -> one list of film ids
  per query, so evaluate.py scores it like everything else.

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.
"""
import src.env_guard  # noqa: F401  (must come before torch/transformers: keeps TensorFlow/JAX off the GPU)

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # small pretrained cross-encoder (about 90 MB), used as is
TOP_N = 30       # how many films from stage 1 get re-scored (chosen up front, not tuned on the test set)
MAX_LEN = 256    # max tokens of query + film text together; shorter is faster on a laptop CPU


class Reranker:
    def __init__(self, catalog, first_stage, top_n=TOP_N):
        self.catalog = catalog
        self.first_stage = first_stage    # any system with .search(queries, k); here, the hybrid output from stage 1
        self.top_n = top_n
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        # this model has a single output number per input pair (a relevance score), not a vector
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(self.device).eval()

    @torch.no_grad()   # we only read scores, we never train this model, so skip gradient tracking
    def score(self, query, film_ids):
        """One relevance score per film for this query (higher = better match)."""
        texts = [self.catalog[i].get("text") or self.catalog[i]["title"] for i in film_ids]   # title if no text
        # The tokenizer glues each (query, film text) pair into ONE input, so the model reads them together.
        # [query] * len(texts) repeats the same query once per film.
        # truncation="longest_first": if the pair is too long (over MAX_LEN tokens), trim whichever of the two
        # (query or film text) is longer, one token at a time. A long film plot gets cut; a short query is left alone.
        batch = self.tokenizer([query] * len(texts), texts, padding=True, truncation="longest_first",
                               max_length=MAX_LEN, return_tensors="pt").to(self.device)
        # .logits has shape (number of films, 1); squeeze(-1) drops the extra dimension -> one score per film
        return self.model(**batch).logits.squeeze(-1).cpu()

    def search(self, queries, k=1000):
        """For each query string, the ids of its top-k films: the stage-1 shortlist re-sorted, then the rest unchanged."""
        results = []
        for query, ranked in zip(queries, self.first_stage.search(queries, k)):   # stage 1: the hybrid's ranked list
            shortlist = ranked[:self.top_n]                                         # only the top N get re-scored
            scores = self.score(query, shortlist)                                   # stage 2: cross-encoder scores
            order = scores.argsort(descending=True).tolist()                        # positions, best score first
            results.append([shortlist[i] for i in order] + ranked[self.top_n:])    # re-sorted top N + untouched rest
        return results
