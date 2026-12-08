"""
dense.py  --  meaning-based search: turn every film into a vector once, then search by closeness.

SUMMARY
  THE IDEA: the model reads a text and outputs a list of 256 numbers (a "vector"). Think of it as a point in
  space: two texts that MEAN similar things land close together, even if they share no words. "a shark terrorizes
  a beach town" ends up near the film Jaws's plot text, which BM25 (exact words only) can miss.

  A DenseIndex = one model + one saved table of film vectors (one row per catalog film).
    1. ENCODE (slow, done once): run all ~178k film texts through the model, save the vectors to
       data/processed/vectors/<name>.npy. Every later run just loads that file instead of re-encoding.
    2. SEARCH (fast): encode the query the same way, then score every film by the DOT PRODUCT between the
       query vector and the film vector. All vectors have length 1, so the dot product equals cosine similarity:
       1 = pointing the same way (same meaning), 0 = unrelated. The films with the highest scores are the results.

  Same code for every dense system; only the model weights differ, so each one gets its own name + vector file:
    name "zeroshot"   -> plain pretrained bge-small, no training (the baseline: what you get "for free")
    name "ft_lr5e5"   -> our fine-tuned BiEncoder, loaded from models/checkpoints/ft_lr5e5.pt
  The interface matches BM25Index / RandomRanker:  DenseIndex(catalog, name).search(queries, k)
  returns one list of film ids per query, so evaluate.py can score all systems the same way.
  Encoding the whole catalog needs a GPU (hours on a laptop CPU); searching afterwards is quick anywhere.

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.
"""
import src.env_guard  # noqa: F401  (must come before torch/transformers: keeps TensorFlow/JAX off the GPU)

import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

from src.model.encoder import MODEL_NAME, BiEncoder, tokenize

VECTOR_DIR = "data/processed/vectors"   # where each model's film-vector table is saved
CHECKPOINT_DIR = "models/checkpoints"   # where train.py saved the fine-tuned weights
MAX_Q, MAX_D = 128, 256                 # max tokens per query / per film text (same cut-offs as training)
BATCH = 256                             # texts encoded at once; no gradients are stored, so this fits easily


class ZeroShotBGE(torch.nn.Module):
    """The untouched pretrained bge-small, used as the 'no training' baseline.
    It follows bge's published recipe: the vector of the first token ([CLS]) represents the whole text.
    (Our fine-tuned model replaces this with attention pooling + a projection layer.)"""

    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(MODEL_NAME)

    def forward(self, batch):
        # backbone(...).last_hidden_state = one 384-number vector per token: (batch, length, 384)
        # [:, 0] keeps only the FIRST token's vector ([CLS]); normalize scales it to length 1
        return F.normalize(self.backbone(**batch).last_hidden_state[:, 0], dim=-1)


def load_model(name, device):
    """'zeroshot' -> the untouched bge-small. Anything else -> our BiEncoder, with the weights
    that training saved in models/checkpoints/<name>.pt (name is the --run you trained with)."""
    if name == "zeroshot":
        model = ZeroShotBGE()
    else:
        model = BiEncoder()
        model.load_state_dict(torch.load(f"{CHECKPOINT_DIR}/{name}.pt", map_location="cpu"))  # copy the saved weights in
    return model.to(device).eval()   # .eval() = inference mode (dropout off), so results are repeatable


@torch.no_grad()   # we are only reading outputs, not training, so skip gradient bookkeeping (faster, less memory)
def encode(model, texts, max_len, device):
    """texts -> a (number of texts, 256) table of unit-length vectors, in the SAME order as `texts`.

    Speed trick: batches are padded to their longest text, and short texts padded to a long length are wasted
    work. So we encode the texts shortest-first (each batch then has similar lengths) and put the vectors back
    in the original order at the end."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # text positions, shortest text first
    out = [None] * len(texts)                                        # slot i will hold text i's vector
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]                             # the positions in this batch
        batch = {k: v.to(device) for k, v in tokenize([texts[i] for i in idx], max_len).items()}
        # fp16 = faster maths on the GPU; we convert back to normal precision right after
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            vectors = model(batch).float().cpu()                     # (batch, 256), moved off the GPU to save its memory
        for i, v in zip(idx, vectors):
            out[i] = v                                               # file each vector under its ORIGINAL position
        if (start // BATCH) % 50 == 0:
            print(f"  encoded {min(start + BATCH, len(order))}/{len(order)}", flush=True)   # progress line
    return torch.stack(out)                                          # list of vectors -> one table


class DenseIndex:
    def __init__(self, catalog, name="zeroshot"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_model(name, self.device)                   # needed to encode queries even when film vectors are cached
        path = f"{VECTOR_DIR}/{name}.npy"
        if os.path.exists(path):                                     # the films were encoded before: just load the table
            vectors = torch.from_numpy(np.load(path))
        else:                                                        # first time for this model: encode every film (slow)
            print(f"encoding {len(catalog)} films with '{name}' (once; saved to {path})...")
            texts = [film.get("text") or film["title"] for film in catalog]   # film text; title if it has none
            vectors = encode(self.model, texts, MAX_D, self.device)
            os.makedirs(VECTOR_DIR, exist_ok=True)
            np.save(path, vectors.half().numpy())                    # saved in fp16: half the file size, same rankings in practice
        # row i of this table = the vector of catalog film i, so a row number IS a film id
        self.vectors = vectors.float().to(self.device)

    def search(self, queries, k=1000):
        """For each query string, the ids (catalog positions) of its top-k films, best first."""
        q = encode(self.model, list(queries), MAX_Q, self.device).to(self.device)   # one vector per query
        results = []
        for start in range(0, len(q), 128):                          # 128 queries at a time keeps the score table small
            # table of scores: row = a query, column = a film, value = how close their vectors are
            scores = q[start:start + 128] @ self.vectors.T
            results += scores.topk(k, dim=1).indices.tolist()        # per query, the k highest-scoring film ids
        return results
