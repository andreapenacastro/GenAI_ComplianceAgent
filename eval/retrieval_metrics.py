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


def recall_at_k(retrieved_docs: list[str], gold: list[str]) -> float:
    return len(set(retrieved_docs) & set(gold)) / len(gold)


def reciprocal_rank(retrieved_docs: list[str], gold: list[str]) -> float:
    for rank, d in enumerate(retrieved_docs, start=1):
        if d in gold:
            return 1.0 / rank
    return 0.0


def evaluate(index: Index, questions: list[dict], k: int, **search_kwargs) -> dict:
    rows = [q for q in questions if q.get("gold_docs")]
    rec, mrr = [], []
    for q in rows:
        # dedupe doc_ids in rank order: several chunks can share one doc
        docs = list(dict.fromkeys(c.doc_id for c in index.search(q["question"], k=k, **search_kwargs)))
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
    questions = [
        json.loads(line)
        for line in Path(args.questions).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"{'mode':<8} {'rerank':<7} {'n':>3} {'recall@k':>9} {'mrr':>6}")
    for mode in ("bm25", "dense", "hybrid"):
        for rerank in (False, True):
            m = evaluate(index, questions, args.k, mode=mode, rerank=rerank)
            print(f"{mode:<8} {str(rerank):<7} {m['n']:>3} {m[f'recall@{args.k}']:>9.3f} {m['mrr']:>6.3f}")


if __name__ == "__main__":
    main()
