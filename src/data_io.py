"""
data_io.py  --  the two data-loading helpers that every other module uses.

Functions:
  load_catalog()            -> the list of all 178,103 films (dicts with pageid, title, year, text, ...).
                               A film's POSITION in this list is its "film id" everywhere else in the project:
                               rankers return film ids, and the evaluation compares them with the correct film id.
  load_test_queries(catalog) -> the MS-ToT test queries, each with the film id of its correct answer.

  Needs the data files in data/processed/ (run src/data_processing/download_data.py once to get them).

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.
"""
import json

PROCESSED = "data/processed"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_catalog():
    return read_jsonl(f"{PROCESSED}/catalog.jsonl")


def load_test_queries(catalog):
    """Each test query: {query_id, query, gold_title, gold}, where `gold` is the correct film's id."""
    id_of = {film["title"]: i for i, film in enumerate(catalog)}  # catalog titles are unique (checked)
    queries = []
    for row in read_jsonl(f"{PROCESSED}/mstot_queries.jsonl"):
        title = row["film_title"]
        assert title in id_of, f"test film not in the catalog: {title}"
        queries.append({"query_id": row["query_id"], "query": row["query"], "gold_title": title, "gold": id_of[title]})
    return queries
