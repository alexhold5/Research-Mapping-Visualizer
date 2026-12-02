"""
Export the authors and abstracts of the papers the drill-down maps show, for the website's paper details panel.

export_maps.py leaves authors and abstracts out of the map files: they are big, and only needed for the one paper
someone selects. This script reads the papers each cluster file already lists and writes their details next to it:

  maps/<map>/clusters/<id>.json   (from export_maps.py, read here for its arXiv ids)
  maps/<map>/details/<id>.json    {arXiv id: {"authors": [...], "abstract": "...", ["truncated": true]}}

The website fetches a cluster's details file when one of its papers is first selected. The record shape and the
--abstract-chars option match export_points.py (web/pointmap-prototype) so the two can share code later.

Run it after export_maps.py (it only needs the clusters/ folders, so the slow map export doesn't have to be redone):
  python export_details.py
  python export_details.py --abstract-chars 400     # shorter abstracts, if the full text makes the site too big
"""
import argparse
import glob
import json
import os
import re
import time
import unicodedata

import pandas as pd

CSV = os.path.join("web", "public", "data", "enriched_arXiv_scientific_full_dataset.csv")
MAPS_DIR = os.path.join("web", "public", "data", "maps")
CHUNK = 200_000

# ---- LaTeX in author names (the arXiv metadata writes accents like Bal\'azs, \v{S}r\'amek, {\O}bro) ----
BS = "\\"
ACCENTS = {  # LaTeX accent command -> Unicode combining mark
    "'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303", "=": "\u0304", ".": "\u0307",
    "u": "\u0306", "v": "\u030C", "H": "\u030B", "c": "\u0327", "k": "\u0328", "r": "\u030A",
}
LETTERS = {  # LaTeX letter commands -> the letter
    "ss": "ß", "o": "ø", "O": "Ø", "aa": "å", "AA": "Å", "ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ",
    "l": "ł", "L": "Ł", "i": "ı", "j": "ȷ",
}
# \'a  \'{a}  \v{S}  \c c  (symbol accents may be followed directly by the letter; letter accents need a space or {})
ACCENT_RE = re.compile(
    r"\\(['`^\"~=.])\s*\{?\s*(\\?[A-Za-z])\s*\}?"
    r"|\\([uvHckr])(?:\s+|\{\s*)(\\?[A-Za-z])\s*\}?"
)
LETTER_RE = re.compile(r"\\(" + "|".join(sorted(LETTERS, key=len, reverse=True)) + r")(?![A-Za-z])\s?")


def latex_to_text(s):
    """Turn the LaTeX accents and special letters in an author string into Unicode characters."""
    if BS not in s:
        return s

    def accent(m):
        cmd = m.group(1) or m.group(3)
        letter = m.group(2) or m.group(4)
        if letter.startswith(BS):  # \'\i = í
            letter = LETTERS.get(letter[1:], letter[1:])
            if letter == "ı":
                letter = "i"
        return unicodedata.normalize("NFC", letter + ACCENTS[cmd])

    s = ACCENT_RE.sub(accent, s)  # accents first: \'\i is an accented i, not a dotless one
    s = LETTER_RE.sub(lambda m: LETTERS[m.group(1)], s)
    s = s.replace(BS, "")
    return s.replace("{", "").replace("}", "")


PARENS = re.compile(r"\([^()]*\)")  # affiliations and footnote marks: "Franz Gahler (Institut fur ...)", "(1)"
SPLIT = re.compile(r",|\band\b")


def parse_authors(value):
    """'C. Bal\\'azs, E. L. Berger and C.-P. Yuan (MSU)' -> ['C. Balázs', 'E. L. Berger', 'C.-P. Yuan']"""
    if not isinstance(value, str) or not value.strip():
        return []
    s = " ".join(value.split())
    while True:  # nested parentheses: remove the innermost first
        stripped = PARENS.sub("", s)
        if stripped == s:
            break
        s = stripped
    s = latex_to_text(s)
    return [a.strip(" ;") for a in SPLIT.split(s) if a.strip(" ;")]


def clean(text):
    return " ".join(str(text).split()) if isinstance(text, str) else ""


def trim(text, limit):
    """Cut `text` to at most `limit` characters on a word boundary (same as export_points.py). Returns (text, trimmed)."""
    if not limit or len(text) <= limit:
        return text, False
    cut = text[:limit]
    space = cut.rfind(" ")
    if space > limit * 0.6:
        cut = cut[:space]
    return cut.rstrip(" .,;:") + "\u2026", True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=CSV)
    parser.add_argument("--maps", default=MAPS_DIR)
    parser.add_argument("--abstract-chars", type=int, default=0,
                        help="trim abstracts to this many characters (0 = full text)")
    args = parser.parse_args()
    start = time.time()

    # Which papers each cluster file shows.
    files = {}  # (map, cluster id) -> [arXiv id, ...]
    for path in glob.glob(os.path.join(args.maps, "*", "clusters", "*.json")):
        with open(path, encoding="utf-8") as f:
            papers = json.load(f).get("papers")
        if papers:  # files that only list nodes opening other maps ("opens") have no papers
            map_id = os.path.basename(os.path.dirname(os.path.dirname(path)))
            files[(map_id, os.path.splitext(os.path.basename(path))[0])] = [p[0] for p in papers]
    wanted = {i for ids in files.values() for i in ids}
    print(f"{len(wanted):,} papers in {len(files):,} cluster files")

    # One pass over the CSV, keeping only those papers.
    details = {}
    for n, chunk in enumerate(pd.read_csv(args.csv, usecols=["id", "author", "summary"], dtype=str, chunksize=CHUNK)):
        chunk = chunk[chunk["id"].isin(wanted)]
        for pid, author, summary in zip(chunk["id"], chunk["author"], chunk["summary"]):
            rec = {"authors": parse_authors(author)}
            rec["abstract"], truncated = trim(clean(summary), args.abstract_chars)
            if truncated:
                rec["truncated"] = True
            details[pid] = rec
        print(f"  read {(n + 1) * CHUNK:,} rows, found {len(details):,} ({time.time() - start:.0f}s)", end="\r")
    print()
    missing = len(wanted) - len(details)
    if missing:
        print(f"  {missing:,} papers were not in the CSV; the website shows them without authors or an abstract")

    # One details file per cluster file.
    total = 0
    for (map_id, cluster), ids in files.items():
        out_dir = os.path.join(args.maps, map_id, "details")
        os.makedirs(out_dir, exist_ok=True)
        out = {i: details[i] for i in ids if i in details}
        text = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
        with open(os.path.join(out_dir, f"{cluster}.json"), "w", encoding="utf-8") as f:
            f.write(text)
        total += len(text.encode("utf-8"))
    print(f"Wrote {len(files):,} details files, {total / 1e6:.0f} MB in all "
          f"(~{total / max(1, len(files)) / 1e3:.0f} KB each), in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
