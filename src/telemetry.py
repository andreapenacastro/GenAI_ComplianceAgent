"""Trace format and telemetry (Person 4). Person 5 reads these records.

One `Trace` per answered question, appended as one JSON line to logs/traces.jsonl
(override with the TRACE_PATH env var; TRACE_PATH=off disables writing).

Top-level fields (stable contract for the eval):
    trace_id, timestamp, question, model, planner_model
    status, risk_level, injection_detected, input_flagged_injection
    retrieved_doc_ids   every doc_id handed to the generation step, in order
    cited_doc_ids       doc_ids the answer cites
    tool_calls          [{"name", "args", "source": "llm"|"rule", "ok"}]
    n_tool_calls
    tokens_in, tokens_out   planner + generation, all attempts
    latency_s           wall-clock for the whole question
    cost_usd            0 for local models
    stop_reason         LLM stop reason of the final generation, or "validation_failed" / "llm_error"
    attempts            generation attempts (1 = no retry)
    steps               detailed timeline, see Step
    errors, warnings
"""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import BaseModel, Field

DEFAULT_TRACE_PATH = Path("logs/traces.jsonl")


class Step(BaseModel):
    n: int
    kind: Literal["plan", "tool", "generate"]
    name: str  # planner model, tool name, or generation model
    source: Literal["llm", "rule"] = "llm"  # who decided this step
    args: dict[str, Any] = {}
    output: Any = None  # short, JSON-serialisable summary
    ok: bool = True
    error: str | None = None
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any]
    source: Literal["llm", "rule"]
    ok: bool


class Trace(BaseModel):
    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    question: str
    model: str | None = None
    planner_model: str | None = None
    status: str | None = None
    risk_level: str | None = None
    injection_detected: bool = False
    input_flagged_injection: bool = False
    retrieved_doc_ids: list[str] = []
    cited_doc_ids: list[str] = []
    tool_calls: list[ToolCallRecord] = []
    n_tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    stop_reason: str | None = None
    attempts: int = 0
    steps: list[Step] = []
    errors: list[str] = []
    warnings: list[str] = []

    def add_step(self, **kw: Any) -> Step:
        step = Step(n=len(self.steps) + 1, **kw)
        self.steps.append(step)
        self.tokens_in += step.tokens_in
        self.tokens_out += step.tokens_out
        if step.kind == "tool":
            self.tool_calls.append(ToolCallRecord(name=step.name, args=step.args, source=step.source, ok=step.ok))
            self.n_tool_calls = len(self.tool_calls)
        return step


@contextmanager
def timer() -> Iterator[dict]:
    """with timer() as t: ...  ->  t["s"] holds the elapsed seconds afterwards."""
    t: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield t
    finally:
        t["s"] = round(time.perf_counter() - start, 3)


def trace_path() -> Path | None:
    raw = os.getenv("TRACE_PATH")
    if raw and raw.lower() in ("off", "none", "0", "false"):
        return None
    return Path(raw) if raw else DEFAULT_TRACE_PATH


def log_trace(trace: Trace, path: str | Path | None = None) -> Path | None:
    """Append the trace as one JSON line. Returns the file written, or None if disabled."""
    p = Path(path) if path else trace_path()
    if p is None:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace.model_dump(), ensure_ascii=False, default=str) + "\n")
    return p


def read_traces(path: str | Path = DEFAULT_TRACE_PATH) -> list[Trace]:
    p = Path(path)
    if not p.exists():
        return []
    return [Trace.model_validate_json(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
