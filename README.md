# GenAI_ComplianceAgent

EU AI Act compliance assistant: answers questions with citations to exact articles, using hybrid retrieval over the AI Act (original + consolidated, incl. Digital Omnibus 2026/1744) and the GDPR.

## Setup
```
uv sync
cp .env.example .env
```

## Retrieval (`src/retrieve.py`)
`retrieve(query, filters, k) -> list[Chunk]`

Pipeline: BM25 + dense search -> reciprocal rank fusion (k=60) -> cross-encoder rerank -> top-k.
By default the original 2024 AI Act (`AIA2024-*`) is hidden so pre-Omnibus dates are not returned; GDPR, the Omnibus and the memo stay searchable. Pass `filters={"version": "any"}` to include everything (e.g. "what changed?" questions). A `version` value is matched literally against the version column (`original` also covers GDPR and OMNI).

### Models (exact names)
| Role | Model |
|---|---|
| Embedding | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Local LLM | TODO (Person 3) |
| Judge / API model | TODO (Persons 3, 5) |

### Tests and metrics
```
uv run pytest
uv run python eval/retrieval_metrics.py --chunks data/chunks.parquet --questions eval/golden.jsonl --k 5
```

## Run the app / eval
TODO (Persons 4, 5)

### Excluding recitals (opt-in)
Recitals are explanatory text and are 37% of the chunks; they often outrank the binding article. Pass `filters={"type": ["article", "annex", "memo"]}` to search only those. A list value means "any of these". Not the default, so current behaviour is unchanged. On the golden set (hybrid + reranker, k=5) it raised recall@5 from 0.42 to 0.58 and MRR from 0.27 to 0.41 (18 questions, see `eval/retrieval_results.txt`).
