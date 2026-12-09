# Setup

Run the web app locally in a few commands. You need Python 3.10+, about 1 GB of free disk space, and internet.
No GPU is needed: searches run on a laptop CPU in well under a second.

### 1. Get the code
```bash
git clone https://github.com/jerrylin42/tip-of-tongue-film-search.git
cd tip-of-tongue-film-search
```
Downloads the source code. Large files (data, trained model) are not in git, so they come in steps 4 and 5.

### 2. Make a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```
Gives the project its own private set of Python packages, so it cannot clash with anything already on your machine.

### 3. Install the dependencies
```bash
pip install -r requirements.txt
```
Installs everything the project imports (like PyTorch, Transformers, BM25, Gradio, etc.).

### 4. Download the data
```bash
python -m src.data_processing.download_data
```
Fetches the processed film catalog (about 178k Wikipedia films with plot text) from the `data-v1` GitHub release
into `data/processed/`. It is hosted as a release because it is too big for git. The
app needs the catalog to show film titles, years and plot snippets.

### 5. Download the trained model and search index
```bash
python -m src.data_processing.download_model
```
Fetches three files from the `model-v1` release: the fine-tuned model (`models/checkpoints/`), the
precomputed film vectors, and the BM25 index (both in `data/processed/`). The vectors and index are built
once ahead of time, so the app only has to encode your query at search time instead of re-reading 178k films. This is avoids training. 

### 6. Run the app
```bash
python -m src.app.app
```
Open the link it prints. 

Both download scripts skip files that already exist, so they are safe to re-run. If the app says a file is missing,
it names the download script to run.


