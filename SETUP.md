# Setup

## Data

The processed data (film catalog, training/validation pairs, test set) is hosted as a GitHub Release,
because it is too large for git (the catalog alone is 241 MB). One command downloads it:

```bash
pip install -r requirements.txt
python3 src/data_processing/download_data.py
```

This unpacks six files into `data/processed/`:
`catalog.jsonl`, `train.jsonl`, `val.jsonl`, `mstot_queries.jsonl`, `train_medium.jsonl`, `tomt_report.json`.


