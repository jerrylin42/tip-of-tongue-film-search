"""
catalog.py -- builds the Wikipedia film catalog (Step 1 of the data pipeline)

WHAT THIS FILE DOES (high level)
  Downloads the text of every English Wikipedia film that appears in a yearly film category
  ("1999 films", "2019 films", ...) and saves one row per film. The result is the corpus that
  every search method retrieves from.

  The file is organised as: HELPERS (shared tools), then STAGE 1 to STAGE 4 (the actual work,
  run in order), then RUN (wires the stages together).

    STAGE 1  titles : list the film page titles per year       -> data/raw/titles.tsv
    STAGE 2  intros : article openings, 20 films per request   -> data/raw/intros.jsonl  
    STAGE 3  plots  : the "Plot" section, 50 films per request -> data/raw/plots_fast.jsonl
                      (raw article source, cleaned by wikitext.py; speed not yet measured on the full run)
    STAGE 4  merge  : one row per film; text = plot if the     -> data/processed/catalog.jsonl
                      film has one, otherwise the intro

  Output row: {pageid, title, year, text, text_source ("plot" / "intro" / "none"), n_words}

  (Older runs used a slower one-film-per-request method that saved data/raw/plots.jsonl. That file is
  no longer used, so that all films share the same text cleaning.)

HOW TO RUN (from the project root, in the VS Code terminal)
  Small test (a few minutes; 30 films from 2019 only):
      export WIKI_USER_AGENT="tot-film-search (your_email@example.com)"
      python3 src/data_processing/catalog.py --first 2019 --last 2019 --limit 30
  Real run (overnight; keep the Mac plugged in with the lid open):
      caffeinate -i python3 src/data_processing/catalog.py
  If it stops for any reason, run the same command again.
"""
import argparse
import json
import os
import re
import sys
import time

import requests

from wikitext import strip_markup  # the markup cleaner (see wikitext.py)

API = "https://en.wikipedia.org/w/api.php"
PLOT_BATCH = 50               # raw articles per request (the API's limit)
RAW = "data/raw"              # downloaded pieces (gitignored)
PROCESSED = "data/processed"  # final catalog (gitignored)

# Wikipedia asks every client to identify itself. We read it from an environment variable
# so your email never ends up in the (public) repo.
UA = os.environ.get("WIKI_USER_AGENT")
if not UA:
    sys.exit('Set WIKI_USER_AGENT first, e.g.  export WIKI_USER_AGENT="tot-film-search (you@example.com)"')


# ===========================================================================
# HELPERS
# Summary: tools used by every stage. api_get() makes one Wikipedia request and keeps retrying
# if Wikipedia says "slow down" OR if your internet drops. read_jsonl()/append_jsonl() read and
# write .jsonl files (one JSON record per line), which is how every stage saves its progress.
# ===========================================================================
def api_get(params):
    params = {**params, "format": "json", "maxlag": 5}  # maxlag = back off when Wikipedia's servers are busy
    for attempt in range(20):
        wait = min(60, 5 * (attempt + 1))  # wait 5s, 10s, 15s ... capped at 60s (~15 min total)
        try:
            r = requests.get(API, params=params, headers={"User-Agent": UA}, timeout=30)
        except (requests.ConnectionError, requests.Timeout):  # internet dropped or request hung
            print(f"  network problem, retrying in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code in (429, 500, 502, 503, 504):  # "slow down" or a temporary server error
            wait = int(r.headers.get("Retry-After", wait))  # obey Wikipedia's own wait time if given
            print(f"  Wikipedia says wait ({r.status_code}), retrying in {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()  # any other error (e.g. 403 bad User-Agent) is a real problem: stop
        data = r.json()
        if data.get("error", {}).get("code") == "maxlag":  # servers lagging: wait and retry
            time.sleep(5)
            continue
        return data
    raise RuntimeError("Could not reach Wikipedia after many tries; run the same command again later")


def read_jsonl(path):
    """Yield each record in a .jsonl file. A half-written last line (from a crash) is skipped."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def append_jsonl(f, record):
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    f.flush()  # write to disk right away so a crash loses at most one film


# ===========================================================================
# STAGE 1: titles
# Summary: "Category:2019 films" holds a few pages directly plus sub-categories such as
# "2019 American films". We take the pages of the category and of the sub-categories whose
# name ends in "films" (skipping "... by country/genre" containers, which only hold more categories).
# "List of ..." pages are skipped (not films). Each year is appended to titles.tsv only once
# it is fully collected, and years already in the file are skipped on a rerun.
# ===========================================================================
def category_members(category, kind):
    """All pages (kind='page') or sub-categories (kind='subcat') directly inside a category."""
    titles, cont = [], {}
    while True:  # results come in pages of up to 500; keep following the 'continue' marker
        params = {"action": "query", "list": "categorymembers", "cmtitle": category,
                  "cmtype": kind, "cmlimit": 500, **cont}
        if kind == "page":
            params["cmnamespace"] = 0  # articles only (skips templates, drafts, etc.)
        data = api_get(params)
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        if "continue" not in data:
            return titles
        cont = data["continue"]


def stage1_titles(first, last):
    path = f"{RAW}/titles.tsv"
    seen_years, seen_titles = set(), set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                year, title = line.rstrip("\n").split("\t", 1)
                seen_years.add(int(year))
                seen_titles.add(title)
    with open(path, "a", encoding="utf-8") as f:
        for year in range(first, last + 1):
            if year in seen_years:
                continue
            root = f"Category:{year} films"
            titles = category_members(root, "page")
            for sub in category_members(root, "subcat"):
                if sub.endswith("films") and " by " not in sub:  # "2019 American films" yes, "2019 films by country" no
                    titles += category_members(sub, "page")
            new = [t for t in dict.fromkeys(titles)  # dict.fromkeys = drop duplicates, keep order
                   if not t.startswith("List of") and t not in seen_titles]
            f.write("".join(f"{year}\t{t}\n" for t in new))  # one write per year
            f.flush()
            seen_titles.update(new)
            print(f"{year}: {len(new)} new films")
    # read the whole file back as a list of (year, title)
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t", 1)) for line in f]


# ===========================================================================
# STAGE 2: intros
# Summary: downloads the opening paragraphs of each article, 20 films per request (the API's
# limit for this kind of request). Each film is appended to intros.jsonl as soon as it arrives,
# and titles already in the file are skipped.
# ===========================================================================
def stage2_intros(titles):
    path = f"{RAW}/intros.jsonl"
    done = {r["title"] for r in read_jsonl(path)}
    todo = [t for t in titles if t not in done]
    print(f"intros: {len(done)} done, {len(todo)} to fetch")
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), 20):
            data = api_get({"action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1,
                            "exlimit": 20, "titles": "|".join(todo[i:i + 20])})
            for page in data["query"]["pages"].values():
                append_jsonl(f, {"title": page["title"], "pageid": page.get("pageid"),
                                 "intro": page.get("extract", "")})
            if (i // 20) % 25 == 0:
                print(f"  intros: {min(i + 20, len(todo))}/{len(todo)}")


# ===========================================================================
# STAGE 3: plots
# Summary: downloads the RAW article source (the markup editors type) for 50 films per request,
# cuts out the plot section with extract_plot(), and cleans the markup with strip_markup()
# (in wikitext.py). We chose this over the one-film-per-request "plain text" route because it is
# far faster; wikitext_test.py showed the two give near-identical text. Saves to plots_fast.jsonl;
# titles already in the file are skipped on a rerun.
# ===========================================================================
# Editors name this section differently, so we accept several names. They are tried in this
# order (best first), so a film with both a short "Premise" and a long "Plot" uses the "Plot".
# Each pattern matches the heading at levels 2-4 ("== X ==", "=== X ===", "==== X ====");
# the \1 makes the closing "=" count match the opening one.
PLOT_NAMES = ["plot", "plot summary", "plot synopsis", "synopsis", "summary", "story", "storyline", "premise"]
PLOT_HEADINGS = [re.compile(rf"^(={{2,4}})\s*{name}\s*\1\s*$", re.I | re.M) for name in PLOT_NAMES]
ANY_HEADING = re.compile(r"^(={2,4})[^=].*?\1\s*$", re.M)  # any heading line, used to find where the section ends


def extract_plot(article):
    """Return the plot section of an article, or '' if it has none."""
    for pattern in PLOT_HEADINGS:  # best name first; the first name that exists wins
        m = pattern.search(article)
        if not m:
            continue
        level, end = len(m.group(1)), len(article)
        for h in ANY_HEADING.finditer(article, m.end()):  # section ends at the next heading of the same or higher level
            if len(h.group(1)) <= level:
                end = h.start()
                break
        return article[m.end():end].strip()
    return ""


def stage3_plots(titles):
    path = f"{RAW}/plots_fast.jsonl"
    done = {r["title"] for r in read_jsonl(path)}
    todo = [t for t in titles if t not in done]
    print(f"plots: {len(done)} done, {len(todo)} to fetch")
    start = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), PLOT_BATCH):
            batch = todo[i:i + PLOT_BATCH]
            data = api_get({"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main",
                            "formatversion": "2", "titles": "|".join(batch)})
            articles = {p["title"]: p["revisions"][0]["slots"]["main"]["content"]
                        for p in data["query"]["pages"] if p.get("revisions")}  # missing pages have no revisions
            for title in batch:  # save every requested title (a missing page just gets an empty plot)
                append_jsonl(f, {"title": title, "plot": strip_markup(extract_plot(articles.get(title, "")))})
            n = i + len(batch)
            if (i // PLOT_BATCH) % 40 == 0:  # progress line (with a time estimate) every 2,000 films
                per_film = (time.time() - start) / n
                print(f"  plots: {n}/{len(todo)}  (~{per_film * (len(todo) - n) / 3600:.1f} hours left)")


# ===========================================================================
# STAGE 4: merge
# Summary: joins titles + intros + plots into one row per film and writes catalog.jsonl.
# A film's text is its plot if it has one, otherwise its intro, otherwise empty ("none").
# Prints how many films got each kind of text.
# ===========================================================================
def stage4_merge(items):
    intros = {r["title"]: r for r in read_jsonl(f"{RAW}/intros.jsonl")}
    plots = {r["title"]: r["plot"] for r in read_jsonl(f"{RAW}/plots_fast.jsonl")}
    counts = {"plot": 0, "intro": 0, "none": 0}
    not_downloaded = 0
    with open(f"{PROCESSED}/catalog.jsonl", "w", encoding="utf-8") as f:
        for year, title in items:
            if title not in intros or title not in plots:
                not_downloaded += 1  # no intro or plot saved for this title (expected only in test runs)
                continue
            plot, intro = plots[title], intros[title]["intro"]
            if plot:
                text, source = plot, "plot"
            elif intro.strip():
                text, source = intro.strip(), "intro"
            else:
                text, source = "", "none"
            counts[source] += 1
            append_jsonl(f, {"pageid": intros[title]["pageid"], "title": title, "year": int(year),
                             "text": text, "text_source": source, "n_words": len(text.split())})
    total = sum(counts.values())
    print(f"\ncatalog.jsonl: {total} films ({not_downloaded} titles skipped because nothing was downloaded for them)")
    for source, c in counts.items():
        print(f"  text from {source}: {c} ({c / max(total, 1):.0%})")


# ===========================================================================
# RUN
# Summary: reads the command-line options and runs the four stages in order.
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=1888, help="first year category to crawl")
    ap.add_argument("--last", type=int, default=2026, help="last year category to crawl")
    ap.add_argument("--limit", type=int, default=None, help="only download this many films (for test runs)")
    args = ap.parse_args()

    os.makedirs(RAW, exist_ok=True)
    os.makedirs(PROCESSED, exist_ok=True)

    items = stage1_titles(args.first, args.last)  # list of (year, title)
    if args.limit:
        items = items[:args.limit]
    titles = [title for _, title in items]
    print(f"{len(titles)} films to process")

    stage2_intros(titles)
    stage3_plots(titles)
    stage4_merge(items)


if __name__ == "__main__":
    main()
