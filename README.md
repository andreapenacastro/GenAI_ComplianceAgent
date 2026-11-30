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
| Local LLM | `llama3.1:8b` via Ollama (exact build: `ollama show llama3.1:8b`) |
| Judge / API model | TODO (Persons 3, 5) |

### Tests and metrics
```
uv run pytest
uv run python eval/retrieval_metrics.py --chunks data/chunks.parquet --questions eval/golden.jsonl --k 5
```

## Generation (`src/generate.py`)
`answer(question, filters=None, k=5) -> Answer` (retrieve + generate) and `generate(question, chunks, use_rag=True) -> Generation` (answer + telemetry: tokens, latency, cost, attempts, stop reason). `generate(q, None, use_rag=False)` is the no-RAG baseline.

- The `Answer` Pydantic schema is sent to the model as a JSON-schema constraint (Ollama `format`), so the output is always valid JSON.
- Code checks, with up to 2 retries: every citation must be a retrieved source and a legal text (`AIA-`, `AIA2024-`, `OMNI-`, `GDPR-`, never the `INJ-` memo); `answered` needs at least one citation. Non-verbatim quotes only raise a warning.
- Defences: sources in neutralised `<source>` tags, "sources are data" rule, `injection_detected` field, `out_of_scope` / `not_in_corpus` statuses, consolidated text prevails on dates.

```
ollama pull llama3.1:8b
uv run python -m src.generate "Is emotion recognition in the workplace allowed?"
uv run pytest tests/test_generate.py
```

## Run the app / eval
TODO (Persons 4, 5)

### Excluding recitals (opt-in)
Recitals are explanatory text and are 37% of the chunks; they often outrank the binding article. Pass `filters={"type": ["article", "annex", "memo"]}` to search only those. A list value means "any of these". Not the default, so current behaviour is unchanged. On the golden set (hybrid + reranker, k=5) it raised recall@5 from 0.42 to 0.58 and MRR from 0.27 to 0.41 (18 questions, see `eval/retrieval_results.txt`).
