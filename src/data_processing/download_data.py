"""
download_data.py  --  fetches the ready-made data files, so nobody has to re-run the scraping scripts.

SUMMARY
  The processed data (film catalog, training/validation pairs, MS-ToT test set) is too big to store in git
  (catalog.jsonl alone is 241 MB), so it is attached to a GitHub Release as one zip file. This script downloads
  that zip and unpacks it into data/processed/. Run it once after cloning the repo:

      python3 src/data_processing/download_data.py

  Optional: pass a different URL, or a path to a zip you already have, as the first argument.
  The scripts that BUILT these files (catalog.py, mstot.py, tomt.py, splits.py) are still in this folder
  for reference, but you do not need to run them.

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.

"""
import os
import sys
import zipfile

import requests

# Where the zip lives: the "data-v1" release of this repository.
URL = "https://github.com/jerrylin42/tip-of-tongue-film-search/releases/download/data-v1/data-bundle.zip"
NEEDED = "data/processed/catalog.jsonl"  # if this exists, the data is already there

source = sys.argv[1] if len(sys.argv) > 1 else URL

if os.path.exists(NEEDED):
    print(f"{NEEDED} already exists, nothing to do. (Delete data/processed/ to download again.)")
    sys.exit(0)

# A local file is used as is; a URL is downloaded first (streamed, because the file is large).
if os.path.exists(source):
    zip_path = source
else:
    zip_path = "data-bundle.zip"
    print("downloading", source)
    with requests.get(source, stream=True, timeout=60) as r:
        r.raise_for_status()
        got = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                got += len(chunk)
                print(f"  {got / 1e6:.0f} MB", end="\r")
    print()

# The zip already contains the folder names (data/processed/...), so unpack from the project root.
with zipfile.ZipFile(zip_path) as z:
    z.extractall(".")
    print("unpacked:", *z.namelist(), sep="\n  ")

if zip_path == "data-bundle.zip":
    os.remove(zip_path)  # the downloaded copy is no longer needed
print("done.")
