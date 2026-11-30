"""Split data/corpus.parquet into retrieval chunks in data/chunks.parquet.

A chunk never crosses an article, recital or annex. A record that fits in
--max-words words becomes one chunk. A longer record is split inside itself,
at paragraph or numbered-point boundaries; a single paragraph that is still too
long is split at sentence boundaries.

The default limit (250 words) keeps every chunk under the 512-token limit of
the embedding model (BAAI/bge-small-en-v1.5).

Inputs : data/corpus.parquet (see scripts/parse_data.py)
Output : data/chunks.parquet
Columns: chunk_id (<doc_id>-<n>), doc_id, text, version, date, type, chapter

Usage:
    uv run python scripts/chunk_data.py                  # default: 250 words
    uv run python scripts/chunk_data.py --max-words 200
"""
import argparse
import re
from pathlib import Path

import pandas as pd

CORPUS = Path("data/corpus.parquet")
OUT = Path("data/chunks.parquet")
# 300 words gave one chunk over the 512-token limit of the embedding model
# (AIA-AnnexX-0, 531 tokens). 250 words: max 431 tokens, checked with the
# BAAI/bge-small-en-v1.5 tokenizer.
# TODO: tune (200/250/300) on recall@5 with the golden set.
DEFAULT_MAX_WORDS = 250

SENTENCE_END = re.compile(r"(?<=[.;:])\s+(?=[‘(A-Z0-9])")


def n_words(s):
    return len(s.split())


def pieces(text, max_words):
    """Paragraphs of a record; an over-long paragraph is cut into sentences."""
    for para in text.split("\n"):
        if n_words(para) <= max_words:
            yield para
            continue
        for sent in SENTENCE_END.split(para):
            words = sent.split()
            # Last resort: a single sentence longer than the limit.
            for i in range(0, len(words), max_words):
                yield " ".join(words[i:i + max_words])


def split_text(text, max_words):
    """Pack consecutive pieces into chunks of at most max_words words."""
    if n_words(text) <= max_words:
        return [text]
    chunks, cur, cur_n = [], [], 0
    for piece in pieces(text, max_words):
        w = n_words(piece)
        if cur and cur_n + w > max_words:
            chunks.append("\n".join(cur))
            cur, cur_n = [], 0
        cur.append(piece)
        cur_n += w
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    args = ap.parse_args()

    corpus = pd.read_parquet(CORPUS)
    rows = []
    for r in corpus.itertuples():
        for n, text in enumerate(split_text(r.text, args.max_words)):
            rows.append({
                "chunk_id": f"{r.doc_id}-{n}", "doc_id": r.doc_id, "text": text,
                "version": r.version, "date": r.date, "type": r.type,
                "chapter": r.chapter if pd.notna(r.chapter) else None,
            })
    chunks = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    chunks.to_parquet(OUT, index=False)

    w = chunks["text"].str.split().str.len()
    print(f"{len(corpus)} records -> {len(chunks)} chunks (max {args.max_words} words)")
    print(f"words per chunk: min {w.min()}, median {int(w.median())}, max {w.max()}")
    print("records split into several chunks:", int((chunks["chunk_id"].str.endswith("-1")).sum()))
    print("saved", len(chunks), "chunks to", OUT)


if __name__ == "__main__":
    main()