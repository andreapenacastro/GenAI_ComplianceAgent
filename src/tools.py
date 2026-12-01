"""Agent tools (Person 4): fine calculator, article lookup, law search.

Each tool is a plain Python function with a Pydantic result, plus a JSON-schema spec the
planner LLM sees (Ollama / OpenAI "tools" format). `call_tool(name, args)` runs one and
returns its result together with the chunks the generation step should read as sources.

Fine amounts come from the CONSOLIDATED text (AIA-Art99 and AIA-Art101, 27 July 2026):
    Art. 99(3)  Article 5 prohibited practices          EUR 35 000 000 or 7 %, whichever is higher
    Art. 99(4)  operator / notified-body obligations     EUR 15 000 000 or 3 %, whichever is higher
    Art. 99(5)  incorrect or misleading information      EUR  7 500 000 or 1 %, whichever is higher
    Art. 99(6)  SMEs incl. start-ups: (3), (4), (5)      ... whichever is LOWER
    Art. 99(6a) SMCs (Omnibus): (4) and (5) only         ... whichever is LOWER
    Art. 101(1) general-purpose AI model providers       EUR 15 000 000 or 3 %, whichever is higher
                (imposed by the Commission; no SME/SMC rule in Article 101)
These are maxima ("up to"). The actual fine is set case by case (Article 99(7)).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel

import src.retrieve as retrieval
from src.retrieve import Chunk

CORPUS_PATH = Path("data/corpus.parquet")

# --------------------------------------------------------------------------- fine calculator

Infringement = Literal["prohibited_practice", "operator_obligations", "misleading_info", "gpai"]
CompanySize = Literal["large", "sme", "smc"]


class FineTier(BaseModel):
    fixed_eur: float
    pct: float
    paragraph: str
    doc_id: str
    description: str


FINE_TIERS: dict[str, FineTier] = {
    "prohibited_practice": FineTier(
        fixed_eur=35_000_000, pct=0.07, paragraph="Article 99(3)", doc_id="AIA-Art99",
        description="non-compliance with the prohibited AI practices of Article 5",
    ),
    "operator_obligations": FineTier(
        fixed_eur=15_000_000, pct=0.03, paragraph="Article 99(4)", doc_id="AIA-Art99",
        description="non-compliance with operator or notified-body obligations (Articles 16, 22, "
        "23, 24, 25(2) and (4), 26, 31, 33, 34, 50), e.g. high-risk or transparency obligations",
    ),
    "misleading_info": FineTier(
        fixed_eur=7_500_000, pct=0.01, paragraph="Article 99(5)", doc_id="AIA-Art99",
        description="supplying incorrect, incomplete or misleading information to notified bodies "
        "or national competent authorities",
    ),
    "gpai": FineTier(
        fixed_eur=15_000_000, pct=0.03, paragraph="Article 101(1)", doc_id="AIA-Art101",
        description="infringements by providers of general-purpose AI models (fined by the Commission)",
    ),
}


class FineResult(BaseModel):
    infringement: str
    company_size: str
    turnover_eur: float | None
    fixed_amount_eur: float
    percentage: float
    turnover_amount_eur: float | None
    rule: Literal["higher", "lower"]
    max_fine_eur: float | None  # None when the turnover is unknown and the rule needs it
    legal_basis: list[str]
    doc_ids: list[str]
    explanation: str


def _eur(x: float) -> str:
    return f"EUR {x:,.0f}".replace(",", " ")


def calculate_fine(
    turnover_eur: float | None = None,
    infringement: str = "prohibited_practice",
    company_size: str = "large",
) -> FineResult:
    """Maximum administrative fine under Article 99 / 101 of the consolidated AI Act."""
    if infringement not in FINE_TIERS:
        raise ValueError(f"infringement must be one of {sorted(FINE_TIERS)}, got {infringement!r}")
    if company_size not in ("large", "sme", "smc"):
        raise ValueError(f"company_size must be large, sme or smc, got {company_size!r}")
    if turnover_eur is not None and turnover_eur < 0:
        raise ValueError("turnover_eur cannot be negative")

    tier = FINE_TIERS[infringement]
    legal_basis = [tier.paragraph]
    rule: Literal["higher", "lower"] = "higher"
    if infringement != "gpai":
        if company_size == "sme":
            rule = "lower"
            legal_basis.append("Article 99(6)")
        elif company_size == "smc" and infringement in ("operator_obligations", "misleading_info"):
            rule = "lower"
            legal_basis.append("Article 99(6a)")

    pct_amount = None if turnover_eur is None else round(turnover_eur * tier.pct, 2)
    if pct_amount is None:
        max_fine = tier.fixed_eur if rule == "lower" else None  # "lower" is capped by the fixed amount
    else:
        max_fine = max(tier.fixed_eur, pct_amount) if rule == "higher" else min(tier.fixed_eur, pct_amount)

    pct_txt = f"{tier.pct:.0%}"
    if pct_amount is None:
        calc = f"{_eur(tier.fixed_eur)} or {pct_txt} of total worldwide annual turnover, whichever is {rule}"
        if max_fine is None:
            calc += " (turnover not given, so the percentage cannot be computed)"
        else:
            calc += f": at most {_eur(max_fine)}"
    else:
        calc = (
            f"{_eur(tier.fixed_eur)} vs {pct_txt} of {_eur(turnover_eur)} = {_eur(pct_amount)}; "
            f"whichever is {rule} = {_eur(max_fine)}"
        )
    size_note = {
        "large": "",
        "sme": " SME/start-up: Article 99(6) caps each fine at the LOWER of the two amounts.",
        "smc": (
            " SMC: Article 99(6a) applies the LOWER amount to fines under paragraphs 4 and 5 only."
            if infringement in ("operator_obligations", "misleading_info")
            else " SMC: Article 99(6a) does not cover this paragraph, so the higher amount applies."
        ),
    }[company_size]
    if infringement == "gpai" and company_size != "large":
        size_note = " Article 101 has no SME/SMC reduction."
    explanation = (
        f"Maximum fine for {tier.description} ({', '.join(legal_basis)}): {calc}.{size_note} "
        "This is a ceiling; the actual amount is set case by case (Article 99(7))."
    )
    return FineResult(
        infringement=infringement,
        company_size=company_size,
        turnover_eur=turnover_eur,
        fixed_amount_eur=tier.fixed_eur,
        percentage=tier.pct,
        turnover_amount_eur=pct_amount,
        rule=rule,
        max_fine_eur=max_fine,
        legal_basis=legal_basis,
        doc_ids=[tier.doc_id],
        explanation=explanation,
    )


# --------------------------------------------------------------------------- article lookup

_ROMAN = re.compile(r"^[IVXLC]+$", re.IGNORECASE)


def normalize_ref(ref: str) -> str | None:
    """'Article 99(3)', 'Art. 5', 'Annex III', 'GDPR Article 22', 'recital 47', 'AIA-Art6'
    -> doc_id (consolidated AI Act unless GDPR / 2024 / Omnibus is named). None if unparsable."""
    s = ref.strip()
    if re.match(r"^(AIA|AIA2024|OMNI|GDPR|INJ)-[A-Za-z]+\w*$", s):
        return s
    low = s.lower()
    prefix = "AIA"
    if "gdpr" in low or "2016/679" in low:
        prefix = "GDPR"
    elif "omnibus" in low or "2026/1744" in low:
        prefix = "OMNI"
    elif "2024" in low or "original" in low:
        prefix = "AIA2024"
    m = re.search(r"\bannex\s+([ivxlc]+)\b", low)
    if m:
        return f"{prefix}-Annex{m.group(1).upper()}"
    m = re.search(r"\brecital\s+(\d+)", low)
    if m:
        return f"{prefix}-Rec{int(m.group(1))}"
    m = re.search(r"\b(?:article|art\.?)\s*(\d+)([a-z]?)\b", low)
    if m:
        return f"{prefix}-Art{int(m.group(1))}{m.group(2)}"
    if re.fullmatch(r"\d+[a-z]?", low):
        return f"{prefix}-Art{low}"
    return None


@lru_cache(maxsize=1)
def _corpus() -> dict[str, dict]:
    import pandas as pd

    df = pd.read_parquet(CORPUS_PATH)
    df = df.astype(object).where(df.notna(), None)
    return {r["doc_id"]: r for r in df.to_dict("records")}


@lru_cache(maxsize=1)
def _chunks_by_doc() -> dict[str, list[Chunk]]:
    out: dict[str, list[Chunk]] = {}
    for c in retrieval.load_chunks(retrieval.DEFAULT_CHUNKS_PATH):
        out.setdefault(c.doc_id, []).append(c)
    return out


def chunks_for_doc(doc_id: str) -> list[Chunk]:
    return list(_chunks_by_doc().get(doc_id, []))


class ArticleResult(BaseModel):
    found: bool
    doc_id: str | None
    title: str | None = None
    type: str | None = None
    version: str | None = None
    date: str | None = None
    text: str | None = None
    message: str | None = None


def lookup_article(ref: str) -> ArticleResult:
    """Return the full text of an article, annex or recital by doc_id or citation."""
    doc_id = normalize_ref(ref)
    if doc_id is None:
        return ArticleResult(found=False, doc_id=None, message=f"Could not parse a reference from {ref!r}.")
    row = _corpus().get(doc_id)
    if row is None:
        return ArticleResult(found=False, doc_id=doc_id, message=f"{doc_id} is not in the corpus.")
    return ArticleResult(
        found=True, doc_id=doc_id, title=row.get("title"), type=row.get("type"),
        version=row.get("version"), date=str(row.get("date")) if row.get("date") else None, text=row.get("text"),
    )


# --------------------------------------------------------------------------- law search


def search_law(query: str, include_original: bool = False, k: int = 5, filters: dict | None = None) -> list[Chunk]:
    """Hybrid search over the corpus. include_original=True also searches the 2024 text."""
    f = dict(filters or {})
    if include_original:
        f["version"] = "any"
    return retrieval.retrieve(query, filters=f or None, k=k)


# --------------------------------------------------------------------------- registry

TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_law",
            "description": "Search the EU AI Act (consolidated 2026 text), the Digital Omnibus and the GDPR. "
            "Use it for any legal question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query in English"},
                    "include_original": {
                        "type": "boolean",
                        "description": "Also search the superseded 2024 text, only for 'what changed?' questions",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_article",
            "description": "Get the full text of one provision by reference, e.g. 'Article 6', 'Annex III', "
            "'GDPR Article 22', 'AIA-Art50'.",
            "parameters": {
                "type": "object",
                "properties": {"ref": {"type": "string", "description": "Article, annex or recital reference"}},
                "required": ["ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_fine",
            "description": "Compute the MAXIMUM administrative fine under the AI Act (Articles 99 and 101). "
            "Use it whenever the user asks about a fine or penalty amount.",
            "parameters": {
                "type": "object",
                "properties": {
                    "turnover_eur": {
                        "type": "number",
                        "description": "Total worldwide annual turnover in euros, as a full number "
                        "(EUR 200M = 200000000). Omit if unknown.",
                    },
                    "infringement": {
                        "type": "string",
                        "enum": list(FINE_TIERS),
                        "description": "prohibited_practice (Article 5), operator_obligations (high-risk, "
                        "transparency, provider/deployer duties), misleading_info (wrong information to "
                        "authorities), gpai (general-purpose AI model provider)",
                    },
                    "company_size": {
                        "type": "string",
                        "enum": ["large", "sme", "smc"],
                        "description": "sme = SME or start-up, smc = small mid-cap, large otherwise",
                    },
                },
                "required": ["infringement"],
            },
        },
    },
]

TOOL_NAMES = [t["function"]["name"] for t in TOOL_SPECS]


class ToolOutput(BaseModel):
    name: str
    args: dict[str, Any]
    ok: bool
    result: Any = None  # JSON-serialisable summary for the trace and the planner
    error: str | None = None
    chunks: list[Chunk] = []  # sources handed to the generation step


def _relevant_fine_chunks(doc_id: str, legal_basis: list[str]) -> list[Chunk]:
    """Only the chunks of Article 99/101 that hold the cited paragraphs (keeps the prompt short)."""
    chunks = chunks_for_doc(doc_id)
    paras = [re.search(r"\((\d+a?)\)", b).group(1) for b in legal_basis if re.search(r"\((\d+a?)\)", b)]
    keep = [c for c in chunks if any(re.search(rf"(^|\n){p}\. ", c.text) for p in paras)]
    return keep or chunks[:2]


def fine_result_chunk(res: FineResult) -> Chunk:
    """The calculation as a source the model can read but not cite (TOOL- is not a legal prefix)."""
    return Chunk(
        chunk_id="TOOL-FineCalculator-0",
        doc_id="TOOL-FineCalculator",
        version="n/a",
        type="tool_result",
        text=(
            "Result of the fine calculator tool (computed in code from the consolidated text). "
            f"{res.explanation} Cite {', '.join(res.doc_ids)} ({', '.join(res.legal_basis)}) as the legal "
            "basis, not this tool result."
        ),
    )


def call_tool(name: str, args: dict[str, Any] | None, k: int = 5, filters: dict | None = None) -> ToolOutput:
    """Run one tool. Never raises: errors are returned for the trace and the planner.
    `k` and `filters` are set by the agent (not the LLM) and only apply to search_law."""
    args = dict(args or {})
    try:
        if name == "search_law":
            query = str(args.get("query") or "").strip()
            if not query:
                raise ValueError("query is required")
            include_original = args.get("include_original", False) in (True, "true", "True", 1)
            chunks = search_law(query, include_original=include_original, k=k, filters=filters)
            return ToolOutput(
                name=name, args=args, ok=True, chunks=chunks,
                result={"doc_ids": list(dict.fromkeys(c.doc_id for c in chunks))},
            )
        if name == "lookup_article":
            res = lookup_article(str(args.get("ref") or ""))
            chunks = chunks_for_doc(res.doc_id)[:3] if res.found and res.doc_id else []
            summary = res.model_dump(exclude={"text"})
            if res.text:
                summary["excerpt"] = res.text[:300]
            return ToolOutput(name=name, args=args, ok=res.found, result=summary, chunks=chunks,
                              error=None if res.found else res.message)
        if name == "calculate_fine":
            turnover = args.get("turnover_eur")
            res = calculate_fine(
                turnover_eur=None if turnover in (None, "") else float(turnover),
                infringement=args.get("infringement") or "prohibited_practice",
                company_size=args.get("company_size") or "large",
            )
            chunks = [fine_result_chunk(res)] + _relevant_fine_chunks(res.doc_ids[0], res.legal_basis)
            return ToolOutput(name=name, args=args, ok=True, result=res.model_dump(), chunks=chunks)
        raise ValueError(f"unknown tool {name!r} (available: {TOOL_NAMES})")
    except Exception as exc:  # noqa: BLE001 - reported to the planner, not swallowed
        return ToolOutput(name=name, args=args, ok=False, error=f"{type(exc).__name__}: {exc}")


TOOLS: dict[str, Callable[..., Any]] = {
    "search_law": search_law,
    "lookup_article": lookup_article,
    "calculate_fine": calculate_fine,
}


if __name__ == "__main__":
    import sys

    print(json.dumps(calculate_fine(float(sys.argv[1]) if len(sys.argv) > 1 else 200e6).model_dump(), indent=2))
