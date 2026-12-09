# Setup

Run the web app with commands. Needs Python 3.10+, about 1 GB of disk space, and internet.

```bash
git clone https://github.com/jerrylin42/tip-of-tongue-film-search.git
cd tip-of-tongue-film-search
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data_processing.download_data     # film catalog (GitHub release data-v1)
python -m src.data_processing.download_model    # trained model + search index (Github release model-v1)
python -m src.app.app                          
```

The app takes a minute to start the first time (it loads the model and indexes, and downloads the small
`BAAI/bge-small-en-v1.5` base model from Hugging Face). After that, type a description of a film and press Search.
No GPU is needed.

Both download scripts skip files that already exist, so they are safe to re-run.
