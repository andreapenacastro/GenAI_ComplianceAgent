"""Sanity checks for data/corpus.parquet.

Run after scripts/parse_data.py. Exits with a non-zero code if a check fails.
Checks: required columns, unique doc_id, no empty text or title, no leftover
amendment markers or recital numbers in the text, contiguous article and recital
numbering, and record counts per source.

Usage:
    uv run python scripts/validate_data.py
"""
import re
import sys

import pandas as pd

CORPUS = "data/corpus.parquet"
COLUMNS = ["doc_id", "type", "number", "title", "text", "version", "date",
           "celex", "source_file", "markers", "chapter", "n_words"]

# Record counts per source file: (articles, annexes, recitals).
# Counted from the id attributes in the downloaded files (art_*, anx_*, rct_*).
# Cross-check these against the table of contents on EUR-Lex.
EXPECTED = {
    "aia_consolidated_2026-07-27.html": (119, 14, 0),
    "aia_original_2024.html": (113, 13, 180),
    "omnibus_2026-1744.html": (4, 0, 47),
    "gdpr_2016-679.html": (99, 0, 173),
}

failures = []


def check(ok, msg):
    print(("OK    " if ok else "FAIL  ") + msg)
    if not ok:
        failures.append(msg)


df = pd.read_parquet(CORPUS)
check(list(df.columns) == COLUMNS, "columns are as documented")
check(df["doc_id"].is_unique, "doc_id is unique")
check((df["text"].str.strip() != "").all(), "no empty text")
check(df["date"].notna().all(), "every record has a date")
check(df.loc[df["type"] != "recital", "title"].str.strip().ne("").all(),
      "every article and annex has a title")
check(~df["text"].str.contains("[▼►◄]").any(), "no amendment marker characters in the text")
check(~df.loc[df["type"] == "recital", "text"].str.match(r"^\(\d+\)").any(),
      "no recital text starts with its number")
check(~df.loc[df["type"] == "article", "text"].str.split("\n").str[0].str.fullmatch(r"Article \S+").any(),
      "no article text starts with its own heading line")

for src, (na, nx, nr) in EXPECTED.items():
    part = df[df["source_file"] == src]
    got = tuple(int((part["type"] == t).sum()) for t in ("article", "annex", "recital"))
    check(got == (na, nx, nr), f"{src}: articles/annexes/recitals = {got}, expected {(na, nx, nr)}")

for src, part in df[df["type"] == "recital"].groupby("source_file"):
    nums = sorted(int(n) for n in part["number"])
    check(nums == list(range(1, len(nums) + 1)), f"{src}: recitals numbered 1..{len(nums)} with no gap")

for src, part in df[df["type"] == "article"].groupby("source_file"):
    base = sorted(int(n) for n in part["number"] if re.fullmatch(r"\d+", n))
    check(base == list(range(1, len(base) + 1)), f"{src}: numeric articles 1..{len(base)} with no gap")

print("\nshortest texts (read these by eye):")
print(df.nsmallest(5, "n_words")[["doc_id", "n_words"]].to_string(index=False))
print("\nlongest texts (will need splitting when chunking):")
print(df.nlargest(5, "n_words")[["doc_id", "n_words"]].to_string(index=False))

print("\nFAILED:" if failures else "\nAll checks passed.", *failures, sep="\n")
sys.exit(1 if failures else 0)
