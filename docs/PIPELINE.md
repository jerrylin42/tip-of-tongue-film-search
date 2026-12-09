# Pipeline Walkthrough (Working Notes)
This is the documentation for my personal step by step progress/workflow in this project. I had AI update this to keep track of my progress and step by step workflow. 
---

## 1. Data, Preprocessing, and Engineering

### Three data sources, three jobs

| Source | What it is | Its job |
|---|---|---|
| **Wikipedia film articles** | Every English Wikipedia film page | The **catalog**: the thing we search over (178,103 films) |
| **TOMT-KIS** (Webis, from Reddit r/tipofmytongue) | 1.28M "I can't remember this movie" posts, some with the answer | **Training and validation**: query -> film pairs |
| **MS-ToT** (Microsoft) | 1,000 hand-collected requests with the answer film | **Test only**: never trained on, used for every reported score |

The catalog is shared; every film is encoded once, so the model can find a film
it never saw during training (only a film that is missing from the catalog, or has no text, is unreachable).

### Phase 1.1: Build the film catalog (`src/data_processing/catalog.py`, helper `wikitext.py`)
1. **Titles**: crawl Wikipedia's "Category: YYYY films" pages for every year -> list of 178k film titles.
2. **Intros**: fetch the first paragraph of every film (20 per request).
3. **Plots**: fetch the raw article text (50 per request) and cut out the Plot / Synopsis section; strip the
   Wikipedia markup (links, templates, references) to get clean text. (Chose this "fast" method over the
   one-page-at-a-time method after testing: same text, ~hours instead of ~15 hours.)
4. **Merge**: each film's text = its plot if it has one, otherwise its intro.
- **Output:** `data/processed/catalog.jsonl` (178,103 films; 69% plot text, 31% intro only, ~1% no text).
- Raw leftovers kept as caches: `data/raw/titles.tsv`, `intros.jsonl`, `plots_fast.jsonl`.

### Phase 1.2: Build the test set (`src/data_processing/mstot.py`)
- Download the MS-ToT dataset, keep requests whose answer is a Wikipedia film, and match each answer to a catalog
  film (following Wikipedia redirects).
- **Output:** `data/processed/mstot_queries.jsonl` (787 queries, 741 distinct films). **Test only.**

### Phase 1.3: Build the training pairs (`src/data_processing/tomt.py`)
1. **Download** the two TOMT-KIS files (1.3 GB).
2. **Scan** all 1,279,425 posts. Keep a post only if it is tagged movie, has an answer that is not deleted, has a
   real body, and has at least 10 words. Clean the query (strip tags/markdown/links; cut off any "EDIT: it was X"
   so the answer doesn't leak). 1.28M posts -> 83,733 candidates.
3. **Wikidata**: turn IMDb links in answers into Wikipedia pages.
4. **Match** each answer to a catalog film with a ladder of rules, most reliable first: Wikipedia link, IMDb link,
   answer text equals a film title (year used to pick between same-named films). Ambiguous or weak matches are
   dropped, not guessed.
- **Output:** `pairs_high.jsonl` (44,328 pairs, 14,674 films, used for training), plus `tomt_report.json`
  (counts of every drop reason). Answers matched only by the weaker methods are dropped.

### Phase 1.4: Make the final splits (`src/data_processing/splits.py`)
1. Remove every pair whose film is an MS-ToT test film (3,961 pairs) and any query that copies a test query (1).
2. Keep at most 10 posts per film (one film had 76), so popular films do not dominate.
3. Split **by film**: ~15% of films go to validation and never appear in training.
- **Output:** `train.jsonl` (30,765 pairs / 12,046 films) and `val.jsonl` (5,440 / 2,126 films).


### Things to note
- The catalog covers films only; ~20% of MS-ToT requests have no Wikipedia film page, so they are excluded.
- Label noise: matching is rule-based and imperfect. Noisy training labels can only cost some accuracy; they cannot inflate the test score because the test set is separate and clean.
- Leakage controls: test films removed from training.
- Offensive language from Wikipedia and Reddit is left in as source data (not filtered)


---

## 2. Baselines and evaluation

### Why this step exists
The data is ready, but we cannot improve a model we cannot measure. Before training anything we need:
1. **A fixed ruler.** One scoring script that every system is judged by, so "model A beats model B" is a fair
   statement: same catalog, same 787 test queries, same metrics.
2. **Numbers to beat.** If the fine-tuned model scores 0.20 Recall@10, that means nothing until we know a free,
   no-training method (BM25) scores 0.10 and a random shuffle scores 0.
3. **Evidence for the write-up.** The comparison table and the training curves read the files this step produces.
4. **Parts the later steps reuse.** BM25 returns later as half of the hybrid system and as the tool that finds
   hard negatives for training.

### The task every system is given
For each of the 787 MS-ToT test queries, return the top 1,000 films from the 178,103-film catalog, best first. The
evaluation then looks at where the correct film landed.

### Phase 2.1: Loading the data (`src/data_io.py`)
Reads the catalog and the test queries. A film's position in the catalog list is its **film id**, and every
ranker returns film ids, so there is no title matching anywhere else.

### Phase 2.2: The metrics (`src/evaluation/metrics.py`)
- **Recall@k** (k = 1, 10, 100): the share of queries whose correct film is in the top k. Recall@10 means "on the
  first page of results".
- **MRR**: the average of 1/rank (first place 1, second 0.5, tenth 0.1, missing 0). Rewards being near the top.
- **NDCG@10**: like MRR but only the top 10 count, with a gentler discount.

### Phase 2.3: The scoring script (`src/evaluation/evaluate.py`)
`python -m src.evaluation.evaluate --system <name>` runs one system through the steps above and saves two kinds
of file, described below. Adding a new system later (dense model, hybrid, fine-tuned model) is one more option
in this script, so nothing about the scoring changes.

### Phase 2.4: The first two systems
- **Random** (`src/retrieval/random_baseline.py`, a fixed-seed shuffle): the floor. It scores 0 everywhere, which also confirms the metrics are not
  inflated.
- **BM25** (`src/retrieval/bm25.py`, no training): classic keyword search. Each query word is scored by how rare
  it is across all films and how often it appears in a film's text. Weakness: the words must match, so
  "a ship that goes underwater" does not find a plot that says "submarine". The index is built once (about 35
  seconds) and saved; later runs take about 6 seconds.

### The output files (in `results/`)
| File | What it holds | What it is for |
|---|---|---|
| `results.csv` | One row per system: queries, the five scores, seconds | The scoreboard. Becomes the comparison table in the README and the evidence for "compared approaches" |
| `per_query_<system>.csv` | One line per test query: id, correct film, and the rank where it landed | The raw per-query evidence behind the scores: which queries fail, and by how much |

In `per_query_*.csv` the rank is **blank when the correct film is not in the system's top 1,000**: we only asked for
1,000 films, so its true position is unknown. For BM25 that is 485 of 787 queries (62%): a complete miss.


### Things to note
- Same catalog, queries and metrics for every system is what makes the comparison controlled.
- Random scoring zero is a sanity check on the metrics code, not a result.
- Rank is blank when the film is outside the returned top 1,000, on purpose: the true rank is unknown.
- BM25 is both a baseline and a building block (hybrid fusion, hard-negative mining).

## 3. Training the model and Evaluation

### The goal
Turn the pretrained bge-small model into a film finder for messy descriptions. It reads a query and a film's text,
turns each into a vector, and the closer the vectors, the better the match. We fine-tune it on the 30,765 training
pairs so a query's vector lands near its correct film's vector and far from wrong films. Then we do hyperparameter selection and evaluate various model frameworks against each other on the test set. 

### Files added
| File | What it does |
|---|---|
| `src/model/encoder.py` | The model: bge-small, learned attention pooling, projection layer, LayerNorm. Written with AI help (skeleton and syntax; see ATTRIBUTION.md). |
| `src/model/hard_negatives.py` | Mines 30 look-alike wrong films per training query with BM25 (correct film removed everywhere it appears). |
| `src/model/training.py` | The training loop: batching, loss, masking, weight updates, validation, early stopping, saving. Core written by me. |
| `src/model/validation.py` | Scores the model on held-out validation films after each epoch (recall@10). |
| `src/retrieval/dense.py` | Encodes all 178k films into vectors once, then searches by similarity. Handles zero-shot and fine-tuned models. |
| `src/retrieval/fusion.py` | Reciprocal rank fusion: merges BM25 and dense rankings into the hybrid. |
| `src/env_guard.py` | Keeps TensorFlow/JAX from grabbing the GPU's memory (it caused out-of-memory errors on Kaggle). |
| `src/evaluation/evaluate.py` | Extended with `dense` and `hybrid` systems, so every system is scored the same way. |
| `notebooks/kaggle_train.ipynb` | Runs the 4 training runs and the test evaluation on Kaggle GPUs. |
| `notebooks/analysis.ipynb` | Reads the results to make the hyperparameter table, training curves and comparison chart. |

### The training process

**The model.** bge-small reads the text and gives one vector per token. Learned attention pooling combines them into
one vector: a small layer scores each token, padding is masked out, a softmax turns the scores into weights, and the
vector is the weighted average. It starts as plain averaging (zero-initialised) and learns which words matter. A
projection layer shrinks 384 numbers to 256, LayerNorm steadies them, and the result is scaled to length 1 so a dot
product equals cosine similarity.

**Batching.** A PyTorch DataLoader serves batches of 64 training queries, shuffled every epoch (480 steps per
epoch, 3 epochs). Each query comes with its correct film and **one hard negative**, picked at random from its 30
BM25 look-alikes (a different one each time). So a batch holds 64 queries and 128 films (64 correct, 64 hard
negatives): every query has its own correct film and 127 wrong ones to learn from.

**The loss.** Contrastive cross-entropy (InfoNCE). Each query scores every film in the batch (dot product divided by
a temperature of 0.05, so the softmax is sharp), and the loss is the cross-entropy against "my correct film should
get the highest probability". It is smooth and graded, which recall and MRR are not, so those only judge the model.

**Masking duplicate films.** The same film can appear twice in a batch (about 22% of batches), or another query's
hard negative can be my correct film. Both would tell the model that a correct film is wrong, giving
contradictory signal. So any film column that is the same film as the query's correct film, but is not its own
column, is masked out (score set to -1e4) using film ids. This keeps the true positive and hides the false ones.

**Weight updates.** Each step: clear old gradients, backpropagate the loss, undo the fp16 scaling, clip the gradient
size to 1.0 (a safety against one bad batch), and let the optimizer step. The optimizer is AdamW with **two learning
rates**: small for the pretrained backbone (the one we tuned) and large (5e-4) for the new layers, which start
random. The rate follows a **warmup (first 10%) then cosine decay** schedule.

**Mixed precision.** The forward pass runs in fp16 (faster, half the memory). Tiny gradients can round to zero in
fp16, so GradScaler multiplies the loss up before backprop and divides back before the update. The loss itself is
computed in fp32.

**Regularization.** Weight decay (0.01, through AdamW) keeps weights from growing; BERT's built-in dropout is on
during training; and early stopping on validation recall@10 keeps the best epoch's checkpoint. With only 3 epochs
the patience rule (stop after 2 non-improving epochs) never triggered, so in practice this is best-checkpoint
selection. A fourth run with weight decay off showed it made no measurable difference here.

**Validation.** After every epoch the model is scored on 2,000 validation queries searched against a pool of 20,000
films (their correct films plus distractors the model never trained on). Recall@10 is used instead of the
validation loss because it measures what we are graded on (ranking films) and is not tied to how a batch was built.

**Hyperparameter tuning.** Three learning rates (5e-5, 2e-5, 1e-5), chosen on validation only; the test set is
scored once, for the winner. Four runs total (the three plus the no-weight-decay one), trained two at a time on
Kaggle's two GPUs, about 7 minutes per epoch.

### Results in one line each
- Validation recall@10: lr 5e-5 best (0.4825), then 2e-5 (0.478) and 1e-5 (0.464); validation peaks at epoch 2 in
  every run while training loss keeps falling (the start of overfitting).
- Test recall@10 on MS-ToT: random 0.000, BM25 0.099, zero-shot dense 0.061, fine-tuned dense 0.191, zero-shot
  hybrid 0.112, fine-tuned hybrid 0.219.

### Things to note
- The first overnight run lost its files because the Kaggle session timed out; the fix was a committed run
  ("Save & Run All"), which keeps going without a browser.
- TensorFlow and JAX are preinstalled on Kaggle and each grabs about 75% of the GPU; `env_guard.py` stops that.
- The zero-shot baseline uses plain bge-small without the query prefix its authors recommend, so it may be
  slightly understated.
- The best learning rate (5e-5) is at the edge of the range tried; a higher one might do better.

---

## 4. Reranker experiment (tried, not used)

Idea: add a second stage. The fine-tuned hybrid returns a shortlist, and a **cross-encoder** (reads the query and one
film's text together, so it is more precise but too slow to run on all 178k films) re-sorts the top 30. Files:
`src/retrieval/rerank.py` and a `--system rerank` option in `evaluate.py`. Model: the pretrained
`cross-encoder/ms-marco-MiniLM-L-6-v2`, used as is (no fine-tuning), 256 tokens for query and film text together.

Result on the MS-ToT test set: it made the system **worse**.
| System | Recall@1 | Recall@10 | MRR | NDCG@10 |
|---|---|---|---|---|
| hybrid, fine-tuned | 0.100 | 0.219 | 0.142 | 0.155 |
| hybrid + cross-encoder | 0.018 | 0.135 | 0.059 | 0.067 |
Recall@100 is unchanged (0.385), as it should be: only the top 30 are reordered.

Likely reasons: the cross-encoder was trained on short web questions matched to passages with the answer, not on long
rambling film descriptions; it was never fine-tuned on this task, unlike our dense model; and the 256-token limit
cuts both the query and the plot. Decision: the final system is the fine-tuned hybrid without reranking, and the
multi-stage rubric item is not claimed. Fine-tuning the cross-encoder on our pairs would be the next step.

---

## 5. Web app (the final product)

The last step turns the trained model into something anyone can use: a one-page Gradio app. You paste a messy
description of a film you half remember, press Search, and get the 20 most likely films, each with year, the start of
its plot, and a link to its Wikipedia article. The app uses one pipeline only, the **fine-tuned hybrid** (BM25 + the
fine-tuned bge-small, fused with RRF). The reranker from section 4 is not part of it.

### Files added (`src/app/`)
- `search.py`: the search engine behind the page. `SearchEngine` loads everything once at start-up (catalog, fine-tuned
  checkpoint, saved film vectors, BM25 index), runs one warm-up search so the first real query is not slow, and
  exposes `search(description)`, which returns the top 20 films (rank, title, year, Wikipedia link, 200-character plot
  snippet) and the time taken. If a needed file is missing it stops with a message saying which download script to run.
- `app.py`: the page itself. The title bar (gradient fading to the right), a centered search box, a Search button, a status
  line ("Searched 178,103 films in 0.xx s"), the results table (hidden until the first search), and three example queries
  underneath. It only builds the layout and calls `SearchEngine`; no model code lives here.
- `src/env_guard.py` is imported first so TensorFlow/JAX do not grab memory or slow the start-up.
- `src/data_processing/download_model.py`: downloads the model-v1 release (checkpoint, film vectors, BM25 index) so
  graders do not have to train anything.

### What runs when
- **Once, at start-up:** load the model and the precomputed film vectors (films were encoded offline) and the BM25
  index (a precomputed word-to-film score table). Takes a little while.
- **Per search:** encode only the query text (one short model pass), look up BM25 scores for its words, take dot
  products against all 178k film vectors, fuse the two rankings with RRF, and format the top 20. Well under a second on a laptop CPU.


### Things to note
- The app shows 20 results; the reported metrics are Recall@10, so the app is slightly more generous than the numbers.
- Design choice: keep the page empty and simple. Examples sit below the results so the list is visible without scrolling.

---

