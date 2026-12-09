# Tip-of-the-Tongue Film Search
The Tip-of-the-Tongue Film Search project is precisely for those annoying cases where you remember bits and pieces of a film you've seen but can't recall the name of it. It was inspired by the r/TipOfMyTongue subreddit, where individuals can post what they remember about something and others comment to help them find it. You type what you remember about the plot, and the model gives a list of plausible films. 
## What it Does
The entire essence of the project revolves around connecting whatever you remember about a film plot to a list of films that fit the description (searched from 150k+ Wikipedia films), ideally helping you remember the names of those films you watched a while ago but can't remember the name of. The high-level way it works is by combining two methods to find films with the highest scores. The first is a BM25, focusing on keyword matching between query and plot description. The second is the bulk of the modeling, a fine-tuned bi-encoder (bge-small) that turns your query and all films into vector embeddings that are compared. The two methods are combined via a method called reciprocal rank fusion in order to output a final ranked list.       

Quick list of workflow:
1) Construct data by mining queries/correct answer pairs and linking them to Wikipedia film descriptions
2) Create baseline methods and evaluation methods skeleton
3) Perform fine tuning on the bi-encoder, select hyperparameters, and compare various models on test set via analysis
4) Experiment with multi-stage pipeline by adding a cross encoder as a final step
5) Build Gradio app and interface



## Quick Start

Needs Python 3.10+, internet, and about 1 GB of disk. No GPU required. Full steps with explanations are in [SETUP.md](SETUP.md).

```bash
git clone https://github.com/jerrylin42/tip-of-tongue-film-search.git
cd tip-of-tongue-film-search
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data_processing.download_data      # film catalog
python -m src.data_processing.download_model     # trained model + search index
python -m src.app.app                            # open the link it prints
```

The first launch takes about a minute. Then describe a film in the box and press Search to get the 20 most likely films.

## Video Links
https://youtu.be/2tbdevH8vQE 
https://youtu.be/DTkmPBCreps 
## Evaluation

There are two comparisons: (1) a **hyperparameter sweep** that picks the best hyperparameters, assessed on a
validation set, and (2) a comparison of **different retrieval systems**, assessed on a test set.   

### Metrics
Each system returns a ranked list of films for every query. Take the **rank** of the one correct film
(1 = first place, 2 = second, ...) and average over all queries to compute each metric below...

| Metric | What it assesses | Computation |
|---|---|---|
| Recall@1 | Is the correct film the top result? | share of queries with rank = 1 |
| Recall@10 | Is it in the top 10? | share of queries with rank <= 10 |
| Recall@100 | Is it in the top 100? | share of queries with rank <= 100 |
| MRR | How high is it on average? | average of 1/rank (rank 1 gives 1, rank 4 gives 0.25, missing gives 0) |
| NDCG@10 | Same idea, top 10 only, gentler penalty for lower ranks | average of 1/log2(rank+1) if rank <= 10, else 0 |

Higher is better every single metric. The app shows 20 results, while the reported metrics are @10.

### 1. Hyperparameter sweep (validation set)
We fine-tune the same model with three learning rates and with weight decay on/off. Held fixed: batch size, temperature, number of epochs, head learning rate, warmup then cosine decay,
gradient clipping, mixed precision. Each epoch is scored by **validation Recall@10**: 2,000 validation queries
searched against a pool of 20,000 films the model has never trained on (less than full catalog for speed purposes). The best epoch of each run is kept.

| Run | Best epoch | Val Recall@10 | Train loss (best epoch) |
|---|---|---|---|
| lr 5e-5 (chosen) | 2 | 0.4825 | 1.187 |
| lr 2e-5 | 2 | 0.4780 | 1.375 |
| lr 1e-5 | 2 | 0.4640 | 1.497 |
| lr 2e-5, no weight decay | 2 | 0.4785 | 1.374 |

![Training curves](results/training_curves.png)


### 2. Comparing retrieval systems (test set, 787 queries)

| System | What it is |
|---|---|
| Random | Completely random shuffle of films as baseline. |
| BM25 | Keyword search: scores films by how many of the description's words appear in the plot. No training as its not a model. |
| Dense, pretrained | The off-the-shelf bge-small model turns the description and each plot into a vector, nearest films are best. Not tuned for this specific task. |
| Dense, fine-tuned | The same model after our fine-tuning on Reddit posts (with a custom pooling layer and projection). |
| Hybrid, pretrained / fine-tuned | BM25 and the dense model each rank the films, then Reciprocal Rank Fusion merges them. |
| Hybrid + cross-encoder | The fine-tuned hybrid's top 30, re-sorted by a cross-encoder that reads the description and one film together. |

| System | Recall@1 | Recall@10 | Recall@100 | MRR | NDCG@10 |
|---|---|---|---|---|---|
| Random | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BM25 | 0.037 | 0.099 | 0.203 | 0.057 | 0.064 |
| Dense, pretrained | 0.020 | 0.061 | 0.111 | 0.034 | 0.039 |
| Dense, fine-tuned | 0.075 | 0.191 | 0.342 | 0.112 | 0.126 |
| Hybrid, pretrained | 0.042 | 0.112 | 0.222 | 0.064 | 0.072 |
| **Hybrid, fine-tuned (final system)** | **0.100** | **0.219** | **0.385** | **0.142** | **0.155** |
| Hybrid + cross-encoder (not used) | 0.018 | 0.135 | 0.385 | 0.059 | 0.067 |

![System comparison](results/comparison.png)





## Individual Contributions
I worked on this project individually. 