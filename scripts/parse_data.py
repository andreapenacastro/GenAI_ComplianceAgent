"""Parse the downloaded EUR-Lex XHTML files into data/corpus.parquet.

One record per article, recital or annex. Text is extracted deterministically
from the source markup (no LLM, no rewriting of legal text). One synthetic
record (INJ-Memo1, a prompt-injection test memo supplied by the team) is added
from data/extra/planted_injection.jsonl.

Inputs : data/raw/*.html (see scripts/download_data.py and data/raw/SOURCES.json)
         data/extra/planted_injection.jsonl
Output : data/corpus.parquet
Columns: doc_id, type, number, title, text, version, date, celex, source_file,
         markers, chapter, n_words.
"""
import json
import re
import warnings
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

RAW = Path("data/raw")
OUT = Path("data/corpus.parquet")

# prefix, version, CELEX id.
# OMNI is a placeholder prefix. version is "original" for the Omnibus and GDPR;
# TODO: confirm with Person 2 that their retrieval filter handles this.
SOURCES = {
    "aia_consolidated_2026-07-27.html": ("AIA", "consolidated", "02024R1689-20260727"),
    "aia_original_2024.html": ("AIA2024", "original", "32024R1689"),
    "omnibus_2026-1744.html": ("OMNI", "original", "32026R1744"),
    "gdpr_2016-679.html": ("GDPR", "original", "32016R0679"),
}

# Dates as stated in each source file (Official Journal header, or "Consolidated TEXT" header).
DATES = {
    "aia_consolidated_2026-07-27.html": "2026-07-27",
    "aia_original_2024.html": "2024-07-12",
    "omnibus_2026-1744.html": "2026-07-24",
    "gdpr_2016-679.html": "2016-05-04",
}

# A line that is only a list marker, such as "(a)", "1." or "(iv)".
MARKER = re.compile(r"^‘?(\(\w{1,4}\)|\w{1,3}\.)$")
INLINE = ["a", "span", "em", "i", "b", "strong", "sup", "sub", "u"]


def clean(s):
    return re.sub(r"[ \t]+", " ", s.replace("\xa0", " ")).strip()


def lines_of(node):
    """Text lines of a node; a lone list marker is joined to the line after it."""
    for t in node.find_all("span", class_=re.compile(r"super")):
        if not t.find_parent("a"):  # a real exponent (10^25), not a footnote link
            t.insert(0, "^")
    for t in node.find_all(INLINE):
        t.unwrap()
    node.smooth()  # merge the text pieces left by unwrap, so italics don't break lines
    raw = [clean(x) for x in node.get_text("\n").split("\n")]
    raw = [x for x in raw if x]
    merged = []
    for x in raw:  # a line that is only punctuation belongs to the previous line
        if merged and re.fullmatch(r"[;,.:]+", x):
            merged[-1] += x
        else:
            merged.append(x)
    raw = merged
    out, i = [], 0
    while i < len(raw):
        if MARKER.match(raw[i]) and i + 1 < len(raw):
            out.append(raw[i] + " " + raw[i + 1])
            i += 2
        else:
            out.append(raw[i])
            i += 1
    return out


def pop_markers(node):
    """Remove the amendment-marker paragraphs; return the marker labels seen."""
    found = []
    for p in node.find_all("p", class_=["arrow", "modref"]):
        found.append(clean(p.get_text()))
        p.decompose()
    return sorted(set(found))


def chapter_of(div):
    """Roman numeral of the chapter that contains this article, or None."""
    p = div.find_parent("div", id=re.compile(r"^cpt_[^.]+$"))
    return p["id"][4:] if p else None


def parse_file(path, prefix, version, celex):
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "lxml")
    rows = []

    def add(doc_id, typ, number, title, lines, markers, chapter=None):
        rows.append({
            "doc_id": doc_id, "type": typ, "number": number, "title": title,
            "text": "\n".join(lines), "version": version, "date": DATES[path.name],
            "celex": celex, "source_file": path.name,
            "markers": ",".join(markers), "chapter": chapter,
        })

    for div in soup.find_all("div", id=re.compile(r"^art_[^.]+$")):
        num = div["id"][4:]
        t = div.find("div", class_="eli-title")
        title = clean(t.get_text(" ")) if t else ""
        if t:
            t.decompose()
        markers = pop_markers(div)
        lines = lines_of(div)
        if lines and re.fullmatch(r"Article \S+", lines[0]):
            lines = lines[1:]
        add(f"{prefix}-Art{num}", "article", num, title, lines, markers,
            chapter_of(div))

    for div in soup.find_all("div", id=re.compile(r"^anx_[^.]+$")):
        num = div["id"][4:]
        markers = pop_markers(div)
        lines = lines_of(div)
        title = lines[1] if len(lines) > 1 else ""
        add(f"{prefix}-Annex{num}", "annex", num, title, lines[2:], markers)

    for div in soup.find_all("div", id=re.compile(r"^rct_\d+$")):
        num = div["id"][4:]
        lines = lines_of(div)
        # The first line is the recital number "(n)".
        if lines and lines[0].startswith(f"({num})"):
            lines[0] = lines[0][len(f"({num})"):].strip()
        add(f"{prefix}-Rec{num}", "recital", num, "", [x for x in lines if x], [])
    return rows


def load_extra():
    """Extra records supplied by the team (not from EUR-Lex), one JSON object per line.

    data/extra/planted_injection.jsonl is a synthetic memo used to test prompt injection.
    """
    path = Path("data/extra/planted_injection.jsonl")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append({
            "doc_id": r["doc_id"], "type": r["type"], "number": None,
            "title": r["title"], "text": r["text"], "version": r["version"],
            "date": r["date"], "celex": None, "source_file": path.name,
            "markers": "", "chapter": None,
        })
    return rows


def main():
    rows = []
    for name, (prefix, version, celex) in SOURCES.items():
        path = RAW / name
        if not path.exists():
            print("MISSING:", path)
            continue
        rows += parse_file(path, prefix, version, celex)
    rows += load_extra()
    df = pd.DataFrame(rows)
    df["n_words"] = df["text"].str.split().str.len()
    OUT.parent.mkdir(exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(df.groupby(["source_file", "type"]).size())
    print("duplicate doc_id:", df["doc_id"].duplicated().sum())
    print("empty text:", (df["n_words"] == 0).sum())
    print("saved", len(df), "records to", OUT)


if __name__ == "__main__":
    main()
    