"""
tomt.py -- builds the TRAINING pairs from the TOMT-KIS Reddit data 

WHAT THIS FILE DOES (high level)
  TOMT-KIS is a dump of Reddit's r/tipofmytongue. Each post is someone describing a half-remembered
  thing; for solved posts the dataset also stores the answer (`chosen_answer`). We keep the MOVIE
  posts and turn each one into a training pair:   (the post's text,  the Wikipedia film that answered it)
  Four stages, run in order. The slow ones save their result so a rerun skips them:

    STAGE 1  download : fetch the data file from the Webis server       -> data/raw/<file>  (resumable)
    STAGE 2  scan     : read every post, keep usable movie posts and    -> data/raw/tomt_candidates.jsonl
                        build a clean query from each
    STAGE 3  wikidata : turn IMDb ids found in answers into Wikipedia   -> data/raw/imdb_to_wiki.json
                        titles (a lookup on Wikidata, cached)
    STAGE 4  match    : map each answer to a film in OUR catalog        -> data/processed/pairs_high.jsonl
                        (the ladder of methods is explained below)         pairs_medium.jsonl
                                                                           tomt_report.json

  HIGH-confidence pairs are used for training. MEDIUM-confidence pairs are saved separately and are
  used ONLY for the "clean data vs noisier data" experiment. Everything that is thrown away is counted
  by reason in tomt_report.json, so we can see exactly what the extractor drops and why.

  Splitting into train/validation and removing the MS-ToT test films happens afterwards (splits.py).
  Needs data/processed/catalog.jsonl (from catalog.py) to exist first.

HOW TO RUN (from the project root)
    export WIKI_USER_AGENT="tot-film-search (your_email@example.com)"
    python3 src/data_processing/tomt.py --list                 # prints the files on the Webis server
    python3 src/data_processing/tomt.py --url <URL1> <URL2>  # runs everything (one or more data files)
  Useful options:  --rescan  (redo stage 2 after changing a filter)   --limit 20000  (quick test on a small
  slice of the file; uses separate files so it does not disturb a real run)
"""
import argparse
import csv
import gzip
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
from collections import Counter, defaultdict

import requests

from catalog import read_jsonl, append_jsonl, RAW, PROCESSED, UA  # shared helpers (and the User-Agent) from catalog.py

INDEX_URL = "https://files.webis.de/corpora/corpora-webis/known-item-question-performance-prediction/"
TOMT_FILE_URL = ""         # paste the data file's full URL here (or use --url)
MIN_QUERY_WORDS = 10       # posts shorter than this carry too little to identify a film
MOVIE_TAGS = {"[movie]", "[film]"}  # bracket tags in Reddit titles, e.g. "[TOMT][MOVIE] ..."
# Tags that mean the post is NOT about identifying a film. PLACEHOLDERS: after the first run, tomt_report.json
# lists the most common tags, and we add the real ones here.
# A post tagged [movie] AND one of these is unclear about what it is asking for, so we drop it.
# (Taken from the most-common-tags list of a 20,000-post test scan. [cartoon]/[anime] are NOT here: they can be films.)
NON_MOVIE_TAGS = {"[actor]", "[person]", "[celebrity]", "[tv show]", "[tv]", "[show]", "[song]", "[music]",
                  "[music video]", "[book]", "[game]", "[video game]", "[website]", "[youtube]",
                  "[youtube video]", "[comic]", "[meme]", "[gif]", "[word]", "[reddit post]"}
WDQS = "https://query.wikidata.org/sparql"

# Patterns used by several stages
DELETED_RE = re.compile(r"^\s*\[(?:deleted|removed)\]\s*$", re.I)  # a comment/post that was deleted
LEAK_RE = re.compile(r"^\W*(?:edit|update|solved|resolved|found it|answer)\b", re.I)  # "EDIT: it was X" lines
URL_RE = re.compile(r"https?://\S+")
# A Wikipedia link. It may legitimately END in ")" ("Psycho_(1960_film)"), so ")" is allowed here and
# link_title() removes a ")" that actually belongs to the surrounding markdown "[label](url)".
WIKI_RE = re.compile(r"https?://(?:en\.)?(?:m\.)?wikipedia\.org/wiki/([^\s#?\]>\"']+)", re.I)
IMDB_RE = re.compile(r"imdb\.com/title/(tt\d{6,10})", re.I)
YEAR_RE = re.compile(r"\b(18[89]\d|19\d\d|20[0-3]\d)\b")
PAREN_RE = re.compile(r"\s*\(([^()]*)\)\s*$")  # the "(1978 film)" at the end of a title
STOP = set("the a an of in on to and is it you i he she they we my that this was with for at by as or but not be are".split())
# one-word "answers" that are chatter, not film titles
BAN1 = set("yes no this that what thanks thank maybe same sure wow yeah nope none nothing something anything movie film first second hmm".split())
# phrases people put in front of a title: "I think it's X", "Maybe X", "Sounds like X" ...
HEDGE_RE = re.compile(
    r"^(?:i (?:think|believe|guess)(?: (?:it'?s|its|this is|that'?s))?|i'?m (?:pretty )?sure (?:it'?s|its|this is)|"
    r"pretty sure (?:it'?s|its)|maybe|probably|possibly|sounds like|it sounds like|this sounds like|looks like|"
    r"reminds me of|could be|might be|are you thinking of|you(?:'re| are) thinking of|you might be thinking of|"
    r"it'?s called|the (?:movie|film) is(?: called)?|it'?s|its|that'?s|that is|this is|called|is it|was it|is this|was this)\s+",
    re.I)
HIGH = {"wiki_link", "imdb_link", "answer_equals_title"}   # trusted methods -> training pairs
MEDIUM = {"bracket_title", "title_in_text"}                 # weaker methods -> separate file


# ===========================================================================
# HELPERS: text cleaning
# Summary: norm() turns a title into a comparable form (lowercase, no accents/punctuation).
# clean_query() builds the training query from a post (and cuts off any "EDIT: it was X" leak).
# clean_answer()/phrase_variants() prepare the answer text for matching.
# ===========================================================================
def norm(s):
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))  # remove accents
    s = s.lower().replace("&", " and ")
    s = re.sub(r"['’`]", "", s)                                # ocean's -> oceans
    s = re.sub(r"\b([a-z])\.(?=[a-z]\b)", r"\1", s)                 # l.a. -> la, e.t. -> et
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def link_title(raw):
    """The page title in a Wikipedia link: decode %20 etc., drop a ")" that closes a markdown link,
    drop trailing punctuation from the sentence around it, and turn underscores into spaces."""
    t = urllib.parse.unquote(raw).rstrip(".,;:!")
    while t.endswith(")") and t.count(")") > t.count("("):
        t = t[:-1]
    return t.replace("_", " ")


def split_title(t):
    """'Halloween (1978 film)' -> ('Halloween', '1978 film')"""
    m = PAREN_RE.search(t)
    return (t[:m.start()].strip(), m.group(1)) if m else (t, "")


def is_blank(x):
    return x is None or (isinstance(x, float) and x != x) or (isinstance(x, str) and not x.strip())


def clean_query(title, body):
    title = re.sub(r"\[[^\]]*\]", " ", title)                  # drop the [TOMT][MOVIE] tags
    text = title + "\n" + body
    text = re.sub(r"\[([^\]]*)\]\([^)\s]*\)?", r"\1", text)    # [label](url) -> label
    text = URL_RE.sub(" ", text)
    text = re.sub(r"[*_~>`#^]", " ", text)                     # markdown symbols
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if LEAK_RE.match(line):
            break  # an EDIT/SOLVED line and everything after it may reveal the answer: cut it off
        if line:
            lines.append(line)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def clean_answer(text):
    """Returns (first line, whole answer text, [texts of markdown links])."""
    text = str(text)
    bracket = [m.group(1).strip() for m in re.finditer(r"\[([^\]]+)\]\(", text)]
    t = re.sub(r"\[([^\]]+)\]\([^)\s]*\)?", r"\1", text)
    t = URL_RE.sub(" ", t)
    t = re.sub(r"[*_~>`#^]", " ", t)
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    return (lines[0] if lines else ""), " ".join(lines)[:600], bracket


def phrase_variants(line):
    """Possible titles hidden in an answer line: strip hedges, then also try the text before ? ! , ( : etc."""
    s = line.strip()
    for _ in range(2):
        m = HEDGE_RE.match(s)
        if m:
            s = s[m.end():]
    s = s.strip(" \"'“”‘’")
    variants = [s]
    for sep in ["?", "!", ",", " - ", " – ", " (", ". ", ":"]:
        if sep in s:
            variants.append(s.split(sep, 1)[0])
    return list(dict.fromkeys(v for v in variants if v.strip())), len(norm(s).split())


# ===========================================================================
# STAGE 1: download
# Summary: streams the data file into data/raw/. If the download is interrupted, rerunning continues
# from where it stopped (the unfinished file is kept as <name>.part).
# ===========================================================================
def list_index():
    r = requests.get(INDEX_URL, headers={"User-Agent": UA}, timeout=60)
    print("HTTP", r.status_code)
    print(re.sub(r"[ \t]+", " ", re.sub(r"<[^>]+>", " ", r.text))[:3000])
    print("links:", re.findall(r'href="([^"?][^"]*)"', r.text))


def stage1_download(url):
    dest = f"{RAW}/{os.path.basename(urllib.parse.urlparse(url).path)}"
    if os.path.exists(dest):
        print("already downloaded:", dest)
        return dest
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"User-Agent": UA, **({"Range": f"bytes={have}-"} if have else {})}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        if have and r.status_code != 206:  # the server ignored our request to resume: start over
            have = 0
        got, last_print = have, 0
        with open(part, "ab" if have else "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if got - last_print >= 100 << 20:  # progress every 100 MB
                    print(f"  downloaded {got / 1e6:.0f} MB")
                    last_print = got
    os.rename(part, dest)
    return dest


# ===========================================================================
# STAGE 2: scan
# Summary: reads every post once. A post becomes a "candidate" if it has a movie tag and no non-movie tag,
# has an answer that is not [deleted]/[removed], has a body that was not removed, produces a query of at
# least MIN_QUERY_WORDS words, and is not a duplicate of an earlier query. Every post that is dropped is
# counted by reason. The candidates are saved, so later stages (and reruns) do not need to re-read the big file.
# ===========================================================================
def read_records(path):
    f = gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.endswith(".gz") \
        else open(path, encoding="utf-8", errors="replace", newline="")
    with f:
        if ".csv" in path:
            csv.field_size_limit(sys.maxsize)  # some posts are very long
            yield from csv.DictReader(f)
        else:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def stage2_scan(paths, rescan, limit):  # paths = list of downloaded files
    suffix = "_test" if limit else ""  # a --limit run uses its own files
    cand_path, stats_path = f"{RAW}/tomt_candidates{suffix}.jsonl", f"{RAW}/tomt_scan_stats{suffix}.json"
    if os.path.exists(cand_path) and os.path.exists(stats_path) and not rescan:
        print("scan: using saved candidates (use --rescan to redo)")
        return list(read_jsonl(cand_path)), json.load(open(stats_path))

    stats, tags_seen, seen_queries = Counter(), Counter(), set()
    with open(cand_path, "w", encoding="utf-8") as out:
        for rec in (r for p in paths for r in read_records(p)):  # all files, one after another
            stats["scanned"] += 1
            if limit and stats["scanned"] > limit:
                stats["scanned"] -= 1
                break
            if stats["scanned"] % 200_000 == 0:
                print(f"  scanned {stats['scanned']:,} posts, {stats['candidates']:,} candidates so far")
            title = str(rec.get("title") or rec.get("subject") or "")
            # Tags live in the `categories` field (the dataset's title has them removed); we also still read
            # any "[tag]" left in the title. Everything is normalised to the form "[movie]".
            cats = rec.get("categories") or []
            if isinstance(cats, str):
                cats = re.split(r"[,;|]", cats)
            tags = {t.lower() for t in re.findall(r"\[[^\]]*\]", title)}
            tags |= {"[" + str(c).strip().strip("[]").strip().lower() + "]" for c in cats if str(c).strip()}
            tags_seen.update(tags)
            if not (tags & MOVIE_TAGS):
                continue
            stats["movie_posts"] += 1
            if tags & NON_MOVIE_TAGS:
                stats["drop_non_movie_tag"] += 1
                continue
            answer = rec.get("chosen_answer")
            if is_blank(answer):
                stats["drop_no_answer"] += 1
                continue
            answer = str(answer)
            if DELETED_RE.match(answer):
                stats["drop_deleted_answer"] += 1
                continue
            body = str(rec.get("content") or rec.get("selftext") or "")
            if DELETED_RE.match(body):
                stats["drop_deleted_post"] += 1
                continue
            query = clean_query(title, body)
            if len(query.split()) < MIN_QUERY_WORDS:
                stats["drop_query_too_short"] += 1
                continue
            key = norm(query)
            if key in seen_queries:
                stats["drop_duplicate_query"] += 1
                continue
            seen_queries.add(key)
            stats["candidates"] += 1
            append_jsonl(out, {"post_id": rec.get("id"), "query": query, "answer": answer,
                               "created_utc": rec.get("created_utc")})
    stats = dict(stats)
    stats["top_tags"] = tags_seen.most_common(40)  # to find the real non-movie tags
    json.dump(stats, open(stats_path, "w"))
    return list(read_jsonl(cand_path)), stats


# ===========================================================================
# STAGE 3: wikidata
# Summary: some answers link to IMDb (imdb.com/title/tt1234567). Our catalog has Wikipedia titles, so we
# ask Wikidata which Wikipedia page belongs to each IMDb id, 100 ids per request. Results are cached in
# imdb_to_wiki.json (an empty string means "looked up, no English Wikipedia page"); finished batches are
# kept if the run is interrupted.
# ===========================================================================
def wait_seconds(r, default):
    try:
        return int(r.headers.get("Retry-After", default))
    except ValueError:
        return default


def wikidata_lookup(ids):
    values = " ".join(f'"{x}"' for x in ids)
    query = ("SELECT ?imdb ?name WHERE { VALUES ?imdb { " + values + " } ?item wdt:P345 ?imdb . "
             "?art schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?name . }")
    for attempt in range(5):
        try:
            r = requests.get(WDQS, params={"query": query, "format": "json"}, headers={"User-Agent": UA}, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 200:
            return {b["imdb"]["value"]: b["name"]["value"] for b in r.json()["results"]["bindings"]}
        time.sleep(wait_seconds(r, 5 * (attempt + 1)))
    raise RuntimeError("Wikidata did not answer; run the same command again (finished batches are cached)")


def stage3_wikidata(candidates, limit):
    path = f"{RAW}/imdb_to_wiki{'_test' if limit else ''}.json"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    ids = sorted({i for c in candidates for i in IMDB_RE.findall(c["answer"])} - cache.keys())
    print(f"wikidata: {len(cache)} cached, {len(ids)} ids to look up")
    for s in range(0, len(ids), 100):
        chunk = ids[s:s + 100]
        found = wikidata_lookup(chunk)
        cache.update({i: found.get(i, "") for i in chunk})
        json.dump(cache, open(path, "w"))
        time.sleep(0.5)
    return {k: v for k, v in cache.items() if v}


# ===========================================================================
# STAGE 4: match (answer text -> a film in our catalog)
# Summary: tries a ladder of methods, best first; the first that finds exactly one film wins.
#   HIGH   1. wiki_link           the answer links to the film's Wikipedia page
#          2. imdb_link           the answer links to IMDb, which Wikidata mapped to a Wikipedia page
#          3. answer_equals_title the answer's first line IS a film title (after removing "I think it's ...")
#   MEDIUM 4. bracket_title       the text of a markdown link, [Film Title](url), is a film title
#          5. title_in_text       a 2+ word film title appears inside the answer and covers much of its first line
# A title can belong to several films (remakes). The year mentioned in the answer decides; if it cannot, the
# answer is dropped ("ambiguous" / "year_conflict") rather than guessed. Each film's year comes from its
# title's "(1978 film)" part, else from the year category it was found in.
# ===========================================================================
def load_catalog():
    rows = list(read_jsonl(f"{PROCESSED}/catalog.jsonl"))
    if not rows:
        sys.exit("data/processed/catalog.jsonl is missing or empty. Run catalog.py first.")
    years, title_to_idx, by_base = [], {}, defaultdict(list)
    for i, r in enumerate(rows):
        title_to_idx[r["title"]] = i
        base, paren = split_title(r["title"])
        m = YEAR_RE.search(paren)
        years.append(int(m.group(1)) if m else r["year"])
        key = norm(base)
        if not key:
            continue
        by_base[key].append(i)
        for article in ("the ", "a ", "an "):  # "The Matrix" can also be found as "Matrix"
            if key.startswith(article) and len(key) > len(article) + 2:
                by_base[key[len(article):]].append(i)
    return rows, years, title_to_idx, by_base


def resolve(key, ans_years, cat):
    """Which film does this normalized title mean? Returns (row index or None, status)."""
    _, years, _, by_base = cat
    idxs = list(dict.fromkeys(by_base.get(key, [])))
    if not idxs:
        return None, "none"
    close = lambda y, a: y and abs(y - a) <= 1
    if len(idxs) == 1:
        y = years[idxs[0]]
        if ans_years and y and not any(close(y, a) for a in ans_years):
            return None, "year_conflict"  # the answer mentions a year that does not fit this film
        return idxs[0], "ok"
    if ans_years:  # several films share the title: the year may pick exactly one
        m = [i for i in idxs if any(close(years[i], a) for a in ans_years)]
        if len(m) == 1:
            return m[0], "ok"
    return None, "ambiguous"


def map_answer(answer, cat, imdb_to_wiki):
    """Returns (method, row index or None, detail). When no film is found, method names the reason."""
    _, _, title_to_idx, by_base = cat
    first, body, bracket = clean_answer(answer)
    ans_years = list(dict.fromkeys(int(y) for y in YEAR_RE.findall(re.sub(r"\d{5,}", " ", body))))[:3]

    # 1) a Wikipedia link
    for m in WIKI_RE.finditer(answer):
        t = link_title(m.group(1))
        if t in title_to_idx:
            return "wiki_link", title_to_idx[t], t
        base, paren = split_title(t)
        if paren and "film" not in paren.lower():
            continue  # e.g. "Psycho (novel)": a link to something that is not a film
        i, status = resolve(norm(base), ans_years, cat)
        if status == "ok":
            return "wiki_link", i, t

    # 2) an IMDb link that Wikidata could map to a Wikipedia page
    for m in IMDB_RE.finditer(answer):
        t = imdb_to_wiki.get(m.group(1))
        if t and t in title_to_idx:
            return "imdb_link", title_to_idx[t], t

    # 3) the first line of the answer is a title
    variants, base_len = phrase_variants(first)
    for v in variants:
        key = norm(v)
        n = len(key.split())
        if not key or key not in by_base:
            continue
        if n == 1 and (len(key) < 4 or key in BAN1 or base_len > 4):
            continue  # one short/common word ("yes", "this", "it") is not a reliable title
        i, status = resolve(key, ans_years, cat)
        if status == "ok":
            return "answer_equals_title", i, v

    # 4) the label of a markdown link, [Film Title](url)
    for b in bracket:
        key = norm(split_title(b)[0])
        if key in by_base and not (len(key.split()) == 1 and key in BAN1):
            i, status = resolve(key, ans_years, cat)
            if status == "ok":
                return "bracket_title", i, b

    # 5) a title (2+ words) appears somewhere in the first 400 characters of the answer
    toks = norm(body[:400]).split()
    first_n = max(1, len(norm(first).split()))
    for n in range(min(8, len(toks)), 1, -1):  # try the longest phrases first
        hits = []
        for s in range(len(toks) - n + 1):
            g = " ".join(toks[s:s + n])
            if g in by_base:
                if n == 2 and toks[s] in STOP and toks[s + 1] in STOP:
                    continue
                hits.append(g)
        if hits:
            hits = list(dict.fromkeys(hits))
            if len(hits) > 1:
                return "ambiguous_multi", None, "|".join(hits[:3])  # several different titles: do not guess
            if n >= 3 or n / first_n >= 0.4:  # the title must cover a decent share of the first line
                i, status = resolve(hits[0], ans_years, cat)
                if status == "ok":
                    return "title_in_text", i, hits[0]
                return status, None, hits[0]
            return "weak_text_match", None, hits[0]
    return "no_match", None, ""


def stage4_match(candidates, imdb_to_wiki, scan_stats, limit):
    cat = load_catalog()
    rows = cat[0]
    suffix = "_test" if limit else ""
    methods, drops, films = Counter(), Counter(), set()
    with open(f"{PROCESSED}/pairs_high{suffix}.jsonl", "w", encoding="utf-8") as hi, \
         open(f"{PROCESSED}/pairs_medium{suffix}.jsonl", "w", encoding="utf-8") as med:
        for c in candidates:
            method, idx, detail = map_answer(c["answer"], cat, imdb_to_wiki)
            if idx is None:
                drops[f"no_film:{method}"] += 1
                continue
            film = rows[idx]
            if film["text_source"] == "none":
                drops["film_has_no_text"] += 1  # nothing to learn from or retrieve
                continue
            base = norm(split_title(film["title"])[0])
            if len(base.split()) >= 2 and f" {base} " in f" {norm(c['query'])} ":
                drops["title_in_query"] += 1  # the post already names the film: the pair would teach copying
                continue
            tier = "high" if method in HIGH else "medium"
            methods[method] += 1
            films.add(film["title"])
            append_jsonl(hi if tier == "high" else med, {
                "post_id": c["post_id"], "query": c["query"], "film_title": film["title"], "pageid": film["pageid"],
                "method": method, "tier": tier, "answer": c["answer"][:200], "created_utc": c["created_utc"]})
    n_high = sum(v for k, v in methods.items() if k in HIGH)
    report = {"scan": scan_stats, "pairs_high": n_high, "pairs_medium": sum(methods.values()) - n_high,
              "by_method": dict(methods), "drops_in_matching": dict(drops), "distinct_films": len(films)}
    json.dump(report, open(f"{PROCESSED}/tomt_report{suffix}.json", "w"), indent=1)
    print("\nscan:", {k: v for k, v in scan_stats.items() if k != "top_tags"})
    print("most common tags (add non-movie ones to NON_MOVIE_TAGS):", scan_stats["top_tags"][:25])
    print(f"\npairs: {n_high} high-confidence, {report['pairs_medium']} medium-confidence, {len(films)} distinct films")
    print("by method:", dict(methods))
    print("dropped while matching:", dict(drops.most_common()))


# ===========================================================================
# RUN
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", nargs="+", default=[TOMT_FILE_URL] if TOMT_FILE_URL else [], help="full URL(s) of the TOMT-KIS data file(s)")
    ap.add_argument("--list", action="store_true", help="print the files on the Webis server and stop")
    ap.add_argument("--rescan", action="store_true", help="redo stage 2 even if candidates are saved")
    ap.add_argument("--limit", type=int, default=None, help="only scan this many posts (quick test)")
    args = ap.parse_args()
    if args.list or not args.url:
        list_index()
        print("\nNext: python3 src/data_processing/tomt.py --url <the data file's full URL>")
        return
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(PROCESSED, exist_ok=True)
    paths = [stage1_download(u) for u in args.url]
    candidates, scan_stats = stage2_scan(paths, args.rescan, args.limit)
    imdb_to_wiki = stage3_wikidata(candidates, args.limit)
    stage4_match(candidates, imdb_to_wiki, scan_stats, args.limit)


if __name__ == "__main__":
    main()
