"""
mstot.py -- builds the TEST set from MS-ToT (Step 2 of the data pipeline)

WHAT THIS FILE DOES (high level)
  MS-ToT is a small set of 1,000 real "what's that movie?" questions, labelled with the film
  that answered each one. We use it ONLY to test the finished system, never to train or tune.
  This file turns it into a clean list of test queries, each tied to a film in our catalog:

    STAGE 1  load   : download the dataset and read it, one row per question
    STAGE 2  gold   : get the answer film's Wikipedia title from each question's Wikipedia link
    STAGE 3  match  : make sure each answer film is in our catalog (add it if it is missing)
    STAGE 4  save   : write the test queries and print a summary to check our numbers

  Output: data/processed/mstot_queries.jsonl, one row per test query:
          {query_id, query, gold_title, film_title, match}
          match = "exact" (title already in the catalog), "redirect" (found after following a
          Wikipedia redirect), or "added" (was missing, so we added it to the catalog)

RUN THIS AFTER catalog.py STAGE 1 HAS FINISHED (it needs data/raw/titles.tsv to be complete).
HOW TO RUN (from the project root):
    export WIKI_USER_AGENT="tot-film-search (your_email@example.com)"
    python3 src/data_processing/mstot.py
If it adds films to the catalog, rerun catalog.py afterwards to download their text
(it only downloads what is missing, so it is quick).
"""
import csv
import json
import os
import statistics
import subprocess
import sys
import urllib.parse

from catalog import api_get, RAW, PROCESSED  # reuse the retrying Wikipedia helper from catalog.py

REPO_URL = "https://github.com/microsoft/Tip-of-the-Tongue-Known-Item-Retrieval-Dataset-for-Movie-Identification"
REPO_DIR = f"{RAW}/mstot"
TITLES_FILE = f"{RAW}/titles.tsv"  # the film list written by catalog.py


# ===========================================================================
# STAGE 1: load
# Summary: downloads the dataset (once) and reads ToT.txt. The file has SEVERAL ROWS PER
# QUESTION: each row is one sentence of the question (with labels we do not need), but the
# column QuestionBody repeats the whole question on every row. So we keep one row per question
# (the first), using its QuestionBody. We checked: within a question, the text and the answer
# links are identical on every row. Lines that do not parse (a few records contain line breaks)
# are skipped, and we print how many.
# ===========================================================================
def stage1_load():
    if not os.path.exists(f"{REPO_DIR}/ToT.txt"):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
    with open(f"{REPO_DIR}/ToT.txt", encoding="utf-8-sig", newline="") as f:
        # tab-separated; quote handling is OFF because the question text contains quote characters
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))

    questions, skipped, conflicts = {}, 0, 0
    for r in rows:
        prefix = (r.get("ID") or "").split("-")[0]  # IDs look like "1058-3": question 1058, sentence 3
        if not prefix.isdigit():
            skipped += 1  # a leftover fragment from a record that contains line breaks
            continue
        q = {"query": (r.get("QuestionBody") or "").strip().strip('"').strip(),
             "wiki": (r.get("wikipediaURL") or "").strip(),
             "imdb": (r.get("imdbURL") or "").strip()}
        if prefix not in questions:
            questions[prefix] = q  # first row of this question wins
        elif (q["query"], q["wiki"]) != (questions[prefix]["query"], questions[prefix]["wiki"]):
            conflicts += 1  # rows of one question disagree (we expect 0)
    print(f"read {len(rows)} lines: {len(questions)} questions, {skipped} skipped lines, "
          f"{conflicts} rows that disagree with their question's first row (expect 0)")
    return questions


# ===========================================================================
# STAGE 2: gold titles
# Summary: the "gold" film for a question is the Wikipedia page its wikipediaURL points to,
# e.g. https://en.wikipedia.org/wiki/Phantasm_(film) -> "Phantasm (film)". Questions with no
# Wikipedia link (only an IMDb link, or no link) cannot be scored against a Wikipedia catalog,
# so they are left out and only counted. "List of ..." pages are not films, so they are dropped.
# ===========================================================================
def url_to_title(url):
    if "/wiki/" not in url:
        return None
    title = urllib.parse.unquote(url.split("/wiki/", 1)[1]).split("#")[0]  # decode %20 etc., drop #section
    return title.replace("_", " ")


def stage2_gold(questions):
    gold, imdb_only, neither, list_pages = {}, 0, 0, 0
    for qid, q in questions.items():
        title = url_to_title(q["wiki"])
        if title is None:
            if q["imdb"] or "imdb.com" in q["wiki"]:  # (one question has its IMDb link in the Wikipedia column)
                imdb_only += 1
            else:
                neither += 1
        elif title.startswith("List of"):
            list_pages += 1
        else:
            gold[qid] = title
    print(f"{len(gold)} questions have a Wikipedia film answer; left out: "
          f"{imdb_only} IMDb-only, {neither} with no link, {list_pages} 'List of' pages")
    return gold


# ===========================================================================
# STAGE 3: match to the catalog
# Summary: for each gold title we check it is in our catalog (titles.tsv):
#   1. exact match -> done.
#   2. otherwise ask Wikipedia where the title redirects (MS-ToT sometimes links to an old name
#      or a redirect). If the redirect target is in the catalog -> done ("redirect").
#   3. otherwise the film is real but missing from our year categories. Every MS-ToT answer is a
#      film, so we ADD it to titles.tsv (year 0 = unknown) and catalog.py will download its text
#      next time it runs ("added"). Titles that do not exist on Wikipedia are dropped.
# ===========================================================================
def resolve_redirects(titles):
    """Ask Wikipedia for the final page title behind each title (None if the page does not exist)."""
    out = {}
    for i in range(0, len(titles), 50):  # up to 50 titles per request
        batch = titles[i:i + 50]
        data = api_get({"action": "query", "redirects": 1, "titles": "|".join(batch)})["query"]
        hop = {}  # "from" -> "to", for both capitalisation fixes ("normalized") and redirects
        for key in ("normalized", "redirects"):
            for m in data.get(key, []):
                hop[m["from"]] = m["to"]
        pages = {p["title"]: p for p in data["pages"].values()}
        for title in batch:
            final = title
            for _ in range(5):  # follow the chain of hops (normalise, then redirect)
                if final not in hop:
                    break
                final = hop[final]
            page = pages.get(final)
            out[title] = None if page is None or "missing" in page or "invalid" in page else final
    return out


def stage3_match(gold):
    if not os.path.exists(TITLES_FILE):
        sys.exit("data/raw/titles.tsv not found. Run catalog.py first (its Stage 1 must finish).")
    with open(TITLES_FILE, encoding="utf-8") as f:
        lines = [line.rstrip("\n").split("\t", 1) for line in f]
    catalog = {title for _, title in lines}
    if max(int(year) for year, _ in lines) < 2025:
        print("WARNING: titles.tsv stops before 2025, so catalog.py Stage 1 may not have finished. "
              "Results below would wrongly call films 'missing'.")

    exact = {t for t in gold.values() if t in catalog}
    resolved = resolve_redirects(sorted(set(gold.values()) - exact))

    film_title, match, new_titles = {}, {}, []
    for qid, title in gold.items():
        if title in exact:
            film_title[qid], match[qid] = title, "exact"
            continue
        final = resolved[title]
        if final is None or final.startswith("List of"):
            continue  # page does not exist (or is a list): drop this question
        if final in catalog:
            film_title[qid], match[qid] = final, "redirect"
        else:
            film_title[qid], match[qid] = final, "added"
            catalog.add(final)  # so the same film is only added once
            new_titles.append(final)
    if new_titles:
        with open(TITLES_FILE, "a", encoding="utf-8") as f:
            f.write("".join(f"0\t{t}\n" for t in new_titles))
        print(f"added {len(new_titles)} films to titles.tsv: rerun catalog.py to download their text")
    return film_title, match


# ===========================================================================
# STAGE 4: save and check
# Summary: writes the test queries and prints a summary. The "expected" numbers are what the
# earlier notebook found; DIFF means this run found something different and we should look.
# ===========================================================================
def stage4_save(questions, gold, film_title, match):
    os.makedirs(PROCESSED, exist_ok=True)
    with open(f"{PROCESSED}/mstot_queries.jsonl", "w", encoding="utf-8") as f:
        for qid in film_title:
            f.write(json.dumps({"query_id": qid, "query": questions[qid]["query"], "gold_title": gold[qid],
                                "film_title": film_title[qid], "match": match[qid]}, ensure_ascii=False) + "\n")
    n = len(film_title)
    counts = {m: list(match.values()).count(m) for m in ("exact", "redirect", "added")}
    words = [len(questions[qid]["query"].split()) for qid in film_title]
    print(f"\nsaved {n} test queries to {PROCESSED}/mstot_queries.jsonl")
    print(f"  matched: {counts['exact']} exact, {counts['redirect']} via redirect, {counts['added']} added to catalog")
    print(f"  dropped (page does not exist): {len(gold) - n}")
    print(f"  distinct films: {len(set(film_title.values()))}")
    print(f"  query length in words: median {statistics.median(words):.0f}, "
          f"{sum(w > 190 for w in words) / n:.0%} over 190 (about 256 tokens)")
    print("\nchecks against the earlier notebook run:")
    # 801 in the notebook = 798 here + 2 "List of" pages + 1 question whose "Wikipedia" link is really an IMDb link
    for name, got, expected in [("questions", len(questions), 1000), ("with a Wikipedia film answer", len(gold), 798)]:
        print(f"  {'OK  ' if got == expected else 'DIFF'} {name}: got {got}, expected {expected}")


# ===========================================================================
# RUN
# ===========================================================================
def main():
    questions = stage1_load()
    gold = stage2_gold(questions)
    film_title, match = stage3_match(gold)
    stage4_save(questions, gold, film_title, match)


if __name__ == "__main__":
    main()
