"""
training.py  --  fine-tune the bi-encoder with contrastive loss.

SUMMARY:
  Each step takes B queries. Each query has one correct film (positive) and one
  BM25 hard-negative film. All 2B (positive+negative) films in the batch are candidates for every query.
  The model is trained so each query scores its own correct film highest
  (cross-entropy over the 2B candidates = InfoNCE).
  Duplicate films in a batch are masked out so they can't give contradictory signal.
  After each epoch we measure recall@10 on the validation set (preferred to infonce because we can 
  evaluate on all films) and stop early if it stops improving. The best checkpoint is saved.

RUN (from project root):
  python -m src.model.train --run ft_lr2e5 --lr 2e-5
  python -m src.model.train --run debug --debug      # tiny, fast smoke test

AI Attribution: Claude used for majority of file (batching, optimizer, validation, early stopping) under design choices. 
It provided major assistance in code for weight updating and backprop and debugging. 
I reviewed all code and outputs. 
"""
import os

# Keep TensorFlow/JAX out of this process. Each one grabs ~75% of the GPU memory the moment it loads
# (this caused out-of-memory errors on Kaggle). We only use PyTorch. Must stay above the other imports.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_JAX", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import argparse
import csv
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from src.data_io import PROCESSED, load_catalog, read_jsonl
from src.model.encoder import BiEncoder, tokenize
from src.model.hard_negatives import load_hard_negatives
from src.model.validation import validate

# ---------------- parameters ----------------
BATCH = 64          # queries per step; films per step = 2 * BATCH (positives + negatives)
EPOCHS = 3          # max passes over the training pairs (early stopping may end sooner)
TEMP = 0.05         # temperature: divides scores so softmax is sharp (cosines only span -1..1)
HEAD_LR = 5e-4      # new layers start random, so they learn faster than the pretrained backbone
MAX_Q = 128         # max tokens per query (longer text is cut)
MAX_D = 256         # max tokens per film text
PATIENCE = 2        # stop if validation recall@10 fails to improve this many epochs in a row


class PairData(Dataset):
    """One item = one training pair: (query, correct film, one sampled hard negative)."""

    def __init__(self, pairs, catalog, negatives):
        self.pairs = pairs
        self.negatives = negatives                                   # post_id -> list of 30 wrong film ids
        # film title -> film id (the film's index in the catalog)
        self.id_of = {film["title"]: i for i, film in enumerate(catalog)}
        # film id -> the text we encode (plot/intro; title if the film has no text)
        self.doc_text = [film.get("text") or film["title"] for film in catalog]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        p = self.pairs[i]
        pos_id = self.id_of[p["film_title"]]                         # the correct film
        # pick a DIFFERENT hard negative each time this pair is seen (more variety over epochs)
        neg_id = random.choice(self.negatives[p["post_id"]])
        # we return ids too, because the loss needs them to detect duplicate films
        return p["query"], self.doc_text[pos_id], self.doc_text[neg_id], pos_id, neg_id


def collate(batch):
    """Turns a list of B items into tensors. The DataLoader calls this once per batch."""
    queries, pos, neg, pos_ids, neg_ids = zip(*batch)               # B-long tuples, one per field
    gold_ids = torch.tensor(pos_ids)                                 # (B,)  each query's correct film id
    doc_ids = torch.tensor(pos_ids + neg_ids)                        # (2B,) film id of every column
    return (
        tokenize(list(queries), MAX_Q),                              # query tokens
        tokenize(list(pos) + list(neg), MAX_D),                      # B positives first, then B negatives
        gold_ids,
        doc_ids,
    )


def main():
    # ---- command-line options, so each run is one command and the notebook stays thin ----
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)                          # name -> checkpoint + CSV filenames
    ap.add_argument("--lr", type=float, default=2e-5)                # backbone learning rate
    ap.add_argument("--wd", type=float, default=0.01)                # weight decay (0 for the no-regularization run)
    ap.add_argument("--debug", action="store_true")                  # tiny run to check the code works
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)                                            # same seed -> repeatable runs
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- data ----
    catalog = load_catalog()
    pairs = read_jsonl(f"{PROCESSED}/train.jsonl")
    if args.debug:
        pairs = pairs[:256]                                          # 4 batches is enough to find bugs
    data = PairData(pairs, catalog, load_hard_negatives())
    loader = DataLoader(
        data,
        batch_size=BATCH,
        shuffle=True,     # new order every epoch (rubric item)
        collate_fn=collate,
        drop_last=True,        # skip a short final batch (keeps loss comparable)
        num_workers=0 if args.debug else 2,
    )

    # ---- model + optimizer ----
    model = BiEncoder().to(device)
    # two learning rates: small for the pretrained backbone, large for the new head
    head_params = (list(model.attention_pool.parameters())
                   + list(model.projection.parameters())
                   + list(model.norm.parameters()))
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.lr},
            {"params": head_params, "lr": HEAD_LR},
        ],
        weight_decay=args.wd,
    )

    total_steps = len(loader) * EPOCHS

    # warmup: LR ramps up over the first 10% of steps, then decays along a cosine curve to 0
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    # fp16 is faster and uses less memory; GradScaler stops tiny fp16 gradients rounding to 0 (multiplies loss by big number before backwards)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    log = []                     # one row per epoch -> results/training_<run>.csv
    best, bad_epochs = -1.0, 0

    for epoch in range(EPOCHS):
        model.train()        # train mode (dropout on)
        running_loss = 0.0

        for q_batch, d_batch, gold_ids, doc_ids in tqdm(loader):   # tqdm = live progress bar
            # move everything to the GPU
            q_batch = {k: v.to(device) for k, v in q_batch.items()}
            d_batch = {k: v.to(device) for k, v in d_batch.items()}
            gold_ids, doc_ids = gold_ids.to(device), doc_ids.to(device)

            # forward pass in fp16 (faster); the loss itself is computed in fp32 afterwards (more stable)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                q = model(q_batch)                                   # (B, 256)  one unit vector per query
                d = model(d_batch)                                   # (2B, 256) one unit vector per film

            # Loss + duplicates masking
            scores = q.float() @ d.float().T / TEMP   # (B, 2B): row i = query i's score for every film in the batch
            same = gold_ids[:, None] == doc_ids[None, :] # True if a column is the same film as this query's correct film
            own = torch.eye(len(q), len(doc_ids), dtype=torch.bool, device=device) # True only at each query's own correct column (column i of row i)
            scores = scores.masked_fill(same & ~own, -1e4) # hide duplicates of the correct film with tiny score, but keep the real one
            labels = torch.arange(len(q), device=device) # the right answer for row i is column i
            loss = F.cross_entropy(scores, labels)

            # Weight updating and backprop
            optimizer.zero_grad()  
            scaler.scale(loss).backward()   # compute gradients (loss scaled up from gradscaler for fp16)
            scaler.unscale_(optimizer)                     # undo the scaling so clipping sees true gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cap gradient size (no wild steps)
            scaler.step(optimizer)  # update the weights (just does optimizer.step())
            scaler.update()   # adjust the scaler's scale for the next step if there was an overflow
            scheduler.step()                               # move the learning-rate schedule forward

            running_loss += loss.item()                          # .item() = plain number

        # ---- end of epoch: how good is the model on films it was NOT trained on? ----
        train_loss = running_loss / len(loader)
        recall = validate(model, device)    # recall@10 on the validation set
        model.train()           # validate() switches to eval mode; switch back
        print(f"epoch {epoch + 1}: train loss {train_loss:.4f}  val recall@10 {recall:.4f}")
        log.append({"epoch": epoch + 1, "train_loss": train_loss, "val_recall@10": recall})

        # ---- early stopping: keep the best model, quit if it stops improving ----
        if recall > best:
            best, bad_epochs = recall, 0
            torch.save(model.state_dict(), f"models/checkpoints/{args.run}.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("early stopping")
                break

    # ---- save the training curve for the analysis notebook ----
    with open(f"results/training_{args.run}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_recall@10"])
        w.writeheader()
        w.writerows(log)
    print(f"best val recall@10: {best:.4f}")


if __name__ == "__main__":
    main()