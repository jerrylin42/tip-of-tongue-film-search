"""
download_model.py  --  fetches the trained model, the film vectors and the BM25 index that the web app needs.

SUMMARY
  These three files are too big for git, so they are attached to the "model-v1" GitHub Release of this repository.
  This script downloads them and puts each one where the app expects it. Run it once, after download_data.py:

      python3 src/data_processing/download_model.py

  What it fetches (about 300 MB in total):
    ft_lr5e5.pt      the fine-tuned model weights      -> models/checkpoints/ft_lr5e5.pt
    ft_lr5e5.npy     the saved vector of every film    -> data/processed/vectors/ft_lr5e5.npy
    bm25_index.zip   the keyword-search index          -> unpacked into data/processed/bm25_index/
  A file that is already in place is skipped, so it is safe to run again.
  Optional: pass a different base URL as the first argument.

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.
"""
import os
import sys
import zipfile

import requests

BASE_URL = "https://github.com/jerrylin42/tip-of-tongue-film-search/releases/download/model-v1/"

# (file in the release, where it must end up, a file whose existence means it is already there)
FILES = [
    ("ft_lr5e5.pt", "models/checkpoints/ft_lr5e5.pt", "models/checkpoints/ft_lr5e5.pt"),
    ("ft_lr5e5.npy", "data/processed/vectors/ft_lr5e5.npy", "data/processed/vectors/ft_lr5e5.npy"),
    ("bm25_index.zip", "data/processed/", "data/processed/bm25_index/params.index.json"),   # a zip: unpacked, not copied
]

base = sys.argv[1] if len(sys.argv) > 1 else BASE_URL
if not base.endswith("/"):
    base += "/"


def download(url, dest):
    """Stream a big file to disk. It is written to a temporary name first, so an interrupted download never
    leaves a half-written file that looks finished."""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = dest + ".part"
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        got = 0
        with open(part, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                got += len(chunk)
                print(f"  {got / 1e6:.0f} MB", end="\r")
    os.replace(part, dest)    # now that it is complete, give it its real name
    print()


for name, destination, marker in FILES:
    if os.path.exists(marker):
        print(f"{name}: already in place, skipping.")
        continue
    print(f"downloading {name}")
    if name.endswith(".zip"):
        zip_path = name
        download(base + name, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(destination)        # the zip holds a bm25_index/ folder, so this recreates it
        os.remove(zip_path)                  # the zip is no longer needed
    else:
        download(base + name, destination)

print("done. Start the app with:  python -m src.app.app")
