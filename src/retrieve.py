"""Hybrid retrieval: BM25 + dense, fused with RRF, optional cross-encoder rerank.

Public interface (agreed at kickoff):
    retrieve(query, filters, k) -> list[Chunk]
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_CHUNKS_PATH = Path("data/chunks.parquet")
RRF_K = 60
OLD_ACT_PREFIX = "AIA2024-"  # original 2024 AI Act, hidden by default (stale dates)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    version: str  # "original" | "consolidated"
    date: str | None = None
    type: str | None = None  # article | recital | annex
    chapter: str | None = None


def load_chunks(path: str | Path) -> list[Chunk]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        rows = df.astype(object).where(df.notna(), None).to_dict("records")
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Chunk(**r) for r in rows]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion over ranked lists of item indices."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL)


class Index:
    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([_tokenize(c.text) for c in chunks])
        self.embeddings = _embedder().encode(
            [c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False
        )

    def _allowed(self, filters: dict | None) -> list[int]:
        # Default: hide only the original 2024 AI Act (AIA2024-*), so the pre-Omnibus
        # dates don't come back. GDPR, Omnibus and the memo stay searchable.
        # Passing "version" is literal on the version column; "any" disables the filter
        # (needed for "what changed?" questions that must see AIA2024-*).
        f = dict(filters or {})
        hide_old_act = "version" not in f
        allowed = []
        for i, c in enumerate(self.chunks):
            if hide_old_act and c.doc_id.startswith(OLD_ACT_PREFIX):
                continue
            ok = True
            for key, val in f.items():
                if val in (None, "any"):
                    continue
                got = getattr(c, key, None)
                # a list/tuple/set means "any of these", e.g. {"type": ["article", "annex"]}
                if isinstance(val, (list, tuple, set)):
                    mismatch = got not in val
                else:
                    mismatch = got != val
                if mismatch:
                    ok = False
                    break
            if ok:
                allowed.append(i)
        return allowed

    def search(
        self,
        query: str,
        filters: dict | None = None,
        k: int = 5,
        mode: str = "hybrid",  # bm25 | dense | hybrid
        rerank: bool = True,
        candidates: int = 20,
    ) -> list[Chunk]:
        import numpy as np

        allowed = self._allowed(filters)
        if not allowed:
            return []

        rankings: list[list[int]] = []
        if mode in ("bm25", "hybrid"):
            scores = self.bm25.get_scores(_tokenize(query))
            rankings.append(sorted(allowed, key=lambda i: scores[i], reverse=True)[:candidates])
        if mode in ("dense", "hybrid"):
            q = _embedder().encode(BGE_QUERY_PREFIX + query, normalize_embeddings=True)
            sims = self.embeddings @ q
            rankings.append(sorted(allowed, key=lambda i: sims[i], reverse=True)[:candidates])

        fused = [i for i, _ in rrf_fuse(rankings)][:candidates]
        if rerank and fused:
            scores = _reranker().predict([(query, self.chunks[i].text) for i in fused])
            fused = [fused[j] for j in np.argsort(-np.asarray(scores))]
        return [self.chunks[i] for i in fused[:k]]


_default_index: Index | None = None


def retrieve(query: str, filters: dict | None = None, k: int = 5) -> list[Chunk]:
    """Agreed interface. Lazily builds an index over data/chunks.parquet."""
    global _default_index
    if _default_index is None:
        _default_index = Index(load_chunks(DEFAULT_CHUNKS_PATH))
    return _default_index.search(query, filters=filters, k=k)
