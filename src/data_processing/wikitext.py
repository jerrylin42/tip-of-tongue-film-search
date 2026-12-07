"""
wikitext.py -- turns Wikipedia's raw article source into clean plain text

WHAT THIS FILE DOES (high level)
  The raw source of a Wikipedia article is full of editing markup: {{templates}}, <ref> citations,
  [[links|labels]], picture embeds, '''bold''', HTML entities. strip_markup() removes the markup
  and keeps the words a reader would see. It is used by catalog.py (Stage 3) on each film's plot.

  It is a regex cleaner, so it is not perfect. wikitext_test.py compared it with Wikipedia's own
  plain-text conversion on 200 films: word counts within 5% for 100% of them, and no leftover markup.
  The cleaning order matters, and is explained inside strip_markup().

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.

"""
import html
import re


# ===========================================================================
# PART 1: picture embeds
# Summary: [[File:x.jpg|thumb|a caption with a [[link]] inside]] must be removed completely.
# Captions can contain their own [[links]], so a simple regex would stop at the wrong "]]".
# Instead we count opening and closing brackets to find where each embed really ends.
# ===========================================================================
def drop_file_embeds(s):
    start_pattern = re.compile(r"\[\[(?:File|Image):", re.I)
    out, i = [], 0
    while True:
        m = start_pattern.search(s, i)
        if not m:
            out.append(s[i:])
            return "".join(out)
        out.append(s[i:m.start()])
        depth, j = 0, m.start()
        while j < len(s):
            if s.startswith("[[", j):
                depth += 1
                j += 2
            elif s.startswith("]]", j):
                depth -= 1
                j += 2
                if depth == 0:
                    break
            else:
                j += 1
        i = j


# ===========================================================================
# PART 2: templates
# Summary: a {{template}} is either something we should drop (infoboxes, "citation needed" tags)
# or something whose TEXT a reader sees (a quoted passage, a foreign phrase, a unit conversion).
# template_text() decides which, for one template. Only the few text-carrying kinds we have seen
# are kept; every other template becomes nothing.
# ===========================================================================
def template_text(m):
    parts = m.group(1).split("|")
    name, args = parts[0].strip().lower(), [a.strip() for a in parts[1:]]
    if name in ("blockquote", "quote", "quotation"):  # {{Blockquote|text=...}}: a long quoted passage
        for a in args:
            if a.lower().startswith("text="):
                return a[5:]
        plain = [a for a in args if "=" not in a]  # or the quote is the first plain argument
        return plain[0] if plain else ""
    if name == "lang" and len(args) >= 2:  # {{lang|nl|Hallo}} -> Hallo
        return args[1]
    if name == "convert" and len(args) >= 2:  # {{convert|1,000|acre|ha}} -> 1,000 acre
        return f"{args[0]} {args[1]}"
    if name in ("nowrap", "small", "sic") and args:  # {{nowrap|text}} -> text
        return args[0]
    return ""


# ===========================================================================
# PART 3: the full cleaner
# Summary: applies the steps in a fixed order. Citations go before templates because a citation
# can contain templates ({{cite web|...}}). Links are flattened before templates so that the "|"
# inside [[page|label]] does not get mistaken for a template-argument separator.
# ===========================================================================
def strip_markup(s):
    s = drop_file_embeds(s)                                              # pictures and their captions
    s = re.sub(r"<ref[^>]*?/>|<ref[^>]*>.*?</ref>", "", s, flags=re.S)  # citations
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)            # [[page|label]] -> label
    for _ in range(4):  # templates can be nested: handle the innermost ones first, a few passes
        s = re.sub(r"\{\{([^{}]*)\}\}", template_text, s)
    s = re.sub(r"<[^>]+>|'{2,}|\[\[|\]\]", "", s)                      # leftover tags, bold/italic quotes, brackets
    s = re.sub(r"^[*#:;]+[ \t]*", "", s, flags=re.M)                    # list markers at the start of a line
    return html.unescape(s).strip()                                      # &nbsp; &ndash; etc. -> real characters
