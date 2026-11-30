"""recall@k and MRR for retrieval experiments.

Usage:
    uv run python eval/retrieval_metrics.py --chunks data/chunks.parquet \
        --questions eval/golden.jsonl --k 5

golden.jsonl rows need `question` and `gold_docs` (list of doc IDs).
Questions with empty gold_docs (out of corpus) are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieve import Index, load_chunks  # noqa: E402


def load_questions(path: str) -> list[dict]:
    """Read consecutive JSON objects, whether one per line or pretty-printed over many lines."""
    text = Path(path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    out, i = [], 0
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            return out
        obj, i = decoder.raw_decode(text, i)
        out.append(obj)


def recall_at_k(retrieved_docs: list[str], gold: list[str]) -> float:
    return len(set(retrieved_docs) & set(gold)) / len(gold)


def reciprocal_rank(retrieved_docs: list[str], gold: list[str]) -> float:
    for rank, d in enumerate(retrieved_docs, start=1):
        if d in gold:
            return 1.0 / rank
    return 0.0


def evaluate(index: Index, questions: list[dict], k: int, extra_filters: dict | None = None, **search_kwargs) -> dict:
    rows = [q for q in questions if q.get("gold_docs")]
    rec, mrr = [], []
    for q in rows:
        # dedupe doc_ids in rank order: several chunks can share one doc
        # "what changed?" questions need the original 2024 text, which is hidden by default
        filters = dict(extra_filters or {})
        if q.get("type") == "what-changed":
            filters["version"] = "any"
        filters = filters or None
        docs = list(
            dict.fromkeys(
                c.doc_id for c in index.search(q["question"], filters=filters, k=k, **search_kwargs)
            )
        )
        rec.append(recall_at_k(docs, q["gold_docs"]))
        mrr.append(reciprocal_rank(docs, q["gold_docs"]))
    n = len(rows) or 1
    return {"n": len(rows), f"recall@{k}": sum(rec) / n, "mrr": sum(mrr) / n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks.parquet")
    ap.add_argument("--questions", default="eval/golden.jsonl")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    index = Index(load_chunks(args.chunks))
    questions = load_questions(args.questions)
    # (label, mode, rerank, candidates, extra filters)
    all_types = None
    no_recitals = {"type": ["article", "annex", "memo"]}
    configs = []
    for mode in ("bm25", "dense", "hybrid"):
        for rerank in (False, True):
            configs.append((f"{mode}", mode, rerank, 20, all_types))
    configs += [
        ("hybrid c50", "hybrid", True, 50, all_types),
        ("hybrid no-recitals", "hybrid", True, 20, no_recitals),
        ("hybrid no-rec c50", "hybrid", True, 50, no_recitals),
        ("bm25 no-rec c50", "bm25", True, 50, no_recitals),
    ]
    print(f"{'config':<20} {'rerank':<7} {'n':>3} {'recall@k':>9} {'mrr':>6}")
    for label, mode, rerank, cands, flt in configs:
        m = evaluate(index, questions, args.k, extra_filters=flt, mode=mode, rerank=rerank, candidates=cands)
        print(f"{label:<20} {str(rerank):<7} {m['n']:>3} {m[f'recall@{args.k}']:>9.3f} {m['mrr']:>6.3f}")


if __name__ == "__main__":
    main()
