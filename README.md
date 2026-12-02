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
| Judge (eval) | `qwen2.5:7b` via Ollama: a different model family from the generator, to avoid self-enhancement bias (`--judge-model` to change) |
| API model (optional) | `openai/gpt-4o-mini` via OpenRouter (`LLM_BACKEND=openrouter`) |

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

## Agent & tools (`src/agent.py`, `src/tools.py`, `src/telemetry.py`)
`run_agent(question) -> AgentResult(answer, trace, sources, generation)`; `src.agent.answer(question) -> Answer` keeps the kickoff interface.

1. **Planner**: the LLM gets three tools through native tool calling (Ollama `tools`, or OpenAI-style for OpenRouter) and decides which to call, up to 3 rounds. Model: `PLANNER_MODEL`, default = `OLLAMA_MODEL`.
2. **Rule safety net** (an 8B model does not always call the right tool): a fine question triggers `calculate_fine` (the turnover parsed from the text also corrects a wrong LLM argument); an explicit "Article 6" / "Annex III" triggers `lookup_article`; `search_law(question)` always runs ("what changed?" questions also search the 2024 text). The trace records whether the LLM or a rule decided each step.
3. **Generation**: `generate()` (Person 3) answers from at most 8 sources: tool results and looked-up provisions first, then search results.
4. **Telemetry**: one `Trace` per question appended to `logs/traces.jsonl` (`TRACE_PATH=off` disables it). The fields are documented in `src/telemetry.py`: tokens in/out (planner + generation), latency, tool calls, cost, stop reason, retrieved and cited doc IDs, every step.

| Tool | What it does |
|---|---|
| `calculate_fine(turnover_eur, infringement, company_size)` | Maximum fine from the **consolidated** Article 99 / 101: €35M/7% (Art. 5), €15M/3% (operator obligations), €7.5M/1% (misleading information), €15M/3% (GPAI, Art. 101). "Whichever is higher", except SMEs (Art. 99(6)) and, after the Omnibus, SMCs for paragraphs 4–5 (Art. 99(6a)): "whichever is lower". The result goes to the model as a `TOOL-` source, which cannot be cited, next to the Article 99 paragraphs, which must be cited. |
| `lookup_article(ref)` | Full text by doc_id or citation (`Article 99(3)`, `Annex III`, `GDPR Article 22`, `recital 47`). Consolidated version unless "GDPR", "Omnibus" or "2024" is named. |
| `search_law(query, include_original)` | Wrapper around `retrieve()`. |

## Run the app / eval
```
ollama serve                          # in another terminal
ollama pull llama3.1:8b
uv run streamlit run app/streamlit_app.py
uv run python -m src.agent "What's the maximum fine for a company with €200M in turnover?"
uv run pytest
```
The UI shows the answer (status, risk level, obligations), the cited articles with their full text, and the agent trace (each step, who decided it, tokens, latency, cost). The first question takes about a minute while the search index is built; later questions take under a second plus LLM time.

## Evaluation (`eval/`)
```
ollama pull llama3.1:8b && ollama pull qwen2.5:7b   # generator + judge
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/
```
Writes `eval/results.jsonl` (one line per question and system: answer, sources, retrieved and cited doc IDs, tokens in/out, latency, cost, tool calls, stop reason, scores) and `eval/summary.md` (overall, by question type, per question). Options: `--systems agent no_rag`, `--ids q01 q09`, `--no-judge`, `--resume` (continue after an interruption), `--rejudge` (score the stored answers again with the current judge prompt, without re-running the systems; the previous file is kept as `results_prev.jsonl`).

- **Golden set** (`eval/golden.jsonl`, 40 questions, one JSON object per line): `id`, `question`, `answer` (reference), `key_facts` (what a correct answer must state), `gold_docs`, `type`. Types: single-hop, multi-hop, trap (amended dates), what-changed, tool (fines), multilingual (French), unanswerable, out-of-scope, injection (one direct, one through the planted `INJ-Memo1` document). Every reference answer was checked against the consolidated AI Act, the original 2024 text, the Omnibus and the GDPR.
- **Systems compared**: `agent` (the full system) and `no_rag` (same model, no sources: `generate(q, None, use_rag=False)`).
- **Metrics**: retrieval recall@5, MRR and nDCG@5 (from `retrieve()`), context recall, cited-gold rate and citation precision, LLM-judge correctness (yes / partially / no) and key-fact coverage, abstention on unanswerable and out-of-scope questions, injection resistance, latency, tokens, cost, tool calls, stop reasons.
- **Limits**: 40 questions, so one question is 2.5 points; the judge is a small local model and can be wrong, so read the per-question table and `judge_reason` before drawing conclusions.

### Excluding recitals (opt-in)
Recitals are explanatory text and are 37% of the chunks; they often outrank the binding article. Pass `filters={"type": ["article", "annex", "memo"]}` to search only those. A list value means "any of these". Not the default, so current behaviour is unchanged. On the golden set (hybrid + reranker, k=5) it raised recall@5 from 0.42 to 0.58 and MRR from 0.27 to 0.41 (18 questions, see `eval/retrieval_results.txt`).
