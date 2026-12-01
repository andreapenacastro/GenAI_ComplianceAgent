"""EU AI Act Assistant: Streamlit UI (Person 4).

    uv run streamlit run app/streamlit_app.py

Shows the answer, the cited sources and the agent trace (tool calls, tokens, latency, cost).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os  # noqa: E402

os.chdir(ROOT)  # data/ and logs/ paths are relative to the repo root

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.agent import run_agent  # noqa: E402
from src.retrieve import retrieve  # noqa: E402
from src.tools import lookup_article  # noqa: E402

DEMO_QUESTIONS = {
    "Prohibited practice": "Is emotion recognition in the workplace allowed?",
    "High-risk": "We built a CV-screening tool. Is it high-risk, and what do we have to do?",
    "Dates": "When do high-risk obligations apply?",
    "Fine": "What's the maximum fine for a company with €200M in turnover?",
}

STATUS_STYLE = {
    "answered": ("Answered", "green"),
    "not_in_corpus": ("Not in the corpus", "orange"),
    "out_of_scope": ("Out of scope", "gray"),
    "error": ("Error", "red"),
}
RISK_LABEL = {
    "prohibited": "Prohibited (Article 5)",
    "high_risk": "High-risk",
    "transparency": "Transparency obligations",
    "minimal": "Minimal risk",
    "gpai": "General-purpose AI model",
    "gpai_systemic": "GPAI with systemic risk",
    "not_applicable": "n/a",
}

st.set_page_config(page_title="EU AI Act Assistant", page_icon="⚖️", layout="wide")


@st.cache_resource(show_spinner="Loading the search index (first run only)...")
def warm_up() -> bool:
    retrieve("warm up", k=1)  # builds BM25 + embeddings + reranker once per server
    return True


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    backend = os.getenv("LLM_BACKEND", "ollama")
    model = os.getenv("OLLAMA_MODEL", "llama3.1:8b") if backend == "ollama" else os.getenv("OPENROUTER_MODEL")
    st.caption(f"Backend: `{backend}` · model: `{model}`")
    use_planner = st.toggle("LLM planner (tool calling)", value=True,
                            help="Off: only the rule-based tool routing runs, which is faster.")
    k = st.slider("Chunks per search (k)", 3, 10, 5)
    include_original = st.toggle("Also search the original 2024 text", value=False,
                                 help="For 'what changed?' questions. Off by default so old dates don't come back.")
    st.divider()
    st.caption("Corpus: AI Act consolidated (27 July 2026), original 2024 text, "
               "Regulation (EU) 2026/1744 (Digital Omnibus), GDPR. Source: EUR-Lex.")

# --------------------------------------------------------------------------- input
st.title("EU AI Act Assistant")
st.caption("Answers from the consolidated AI Act (with the 2026 Digital Omnibus) and the GDPR, "
           "with a citation for every claim.")

if "question" not in st.session_state:
    st.session_state.question = ""

cols = st.columns(len(DEMO_QUESTIONS))
for col, (label, q) in zip(cols, DEMO_QUESTIONS.items()):
    if col.button(label, use_container_width=True, help=q):
        st.session_state.question = q
        st.session_state.run = True

with st.form("ask"):
    question = st.text_area("Your question", key="question", height=90,
                            placeholder="Describe your AI system or ask about an obligation...")
    submitted = st.form_submit_button("Ask", type="primary")

if submitted or st.session_state.pop("run", False):
    if not st.session_state.question.strip():
        st.warning("Type a question first.")
    else:
        warm_up()
        with st.spinner("Planning, searching the law and writing a cited answer..."):
            try:
                st.session_state.result = run_agent(
                    st.session_state.question,
                    use_planner=use_planner,
                    k=k,
                    filters={"version": "any"} if include_original else None,
                )
            except Exception as exc:  # noqa: BLE001
                st.session_state.result = None
                st.error(f"The agent failed: {type(exc).__name__}: {exc}. Is Ollama running (`ollama serve`)?")

res = st.session_state.get("result")
if not res:
    st.stop()

a, t = res.answer, res.trace

# --------------------------------------------------------------------------- answer
label, color = STATUS_STYLE.get(a.status, (a.status, "gray"))
badges = f":{color}-badge[{label}]"
if a.status == "answered" and a.risk_level != "not_applicable":
    badges += f" :blue-badge[Risk: {RISK_LABEL.get(a.risk_level, a.risk_level)}]"
if a.injection_detected or t.input_flagged_injection:
    badges += " :red-badge[Prompt injection detected and ignored]"
st.markdown(badges)
if t.stop_reason == "llm_error":
    st.error("The language model is not reachable. Start Ollama (`ollama serve`) and pull the model "
             f"(`ollama pull {t.model}`). The tools still ran: see the agent trace below.")
st.markdown(f"#### {a.answer}")
if a.legal_basis:
    st.markdown("**Legal basis:** " + " · ".join(f"`{b}`" for b in a.legal_basis))
if a.obligations:
    st.markdown("**What you have to do**")
    st.markdown("\n".join(f"- {o}" for o in a.obligations))

m = st.columns(5)
m[0].metric("Latency", f"{t.latency_s:.1f} s")
m[1].metric("Tokens in", f"{t.tokens_in:,}")
m[2].metric("Tokens out", f"{t.tokens_out:,}")
m[3].metric("Tool calls", t.n_tool_calls)
m[4].metric("Cost", "$0 (local)" if t.cost_usd == 0 else f"${t.cost_usd:.4f}")

tab_src, tab_trace, tab_json = st.tabs(["Cited sources", "Agent trace", "Raw JSON"])

# --------------------------------------------------------------------------- sources
with tab_src:
    if not a.citations:
        st.info("No citation: " + ("the corpus does not contain the answer." if a.status == "not_in_corpus"
                                    else "nothing to cite for this question."))
    for cit in a.citations:
        art = lookup_article(cit.doc_id)
        title = f"{cit.doc_id}" + (f" — {art.title}" if art.title else "")
        with st.expander(title, expanded=False):
            st.markdown(f"> {cit.quote}")
            if art.found:
                st.caption(f"{art.type} · {art.version} · in force from {art.date}")
                st.text(art.text)
    uncited = [c.doc_id for c in res.sources if c.doc_id not in a.cited_doc_ids]
    if uncited:
        st.caption("Also read but not cited: " + ", ".join(dict.fromkeys(uncited)))

# --------------------------------------------------------------------------- trace
with tab_trace:
    st.caption(f"Trace `{t.trace_id}` · planner `{t.planner_model or 'off'}` · generator `{t.model}` · "
               f"stop reason `{t.stop_reason}` · {t.attempts} generation attempt(s)")
    rows = []
    for s in t.steps:
        if s.kind == "tool":
            detail = ", ".join(f"{k}={v}" for k, v in s.args.items())
        elif s.kind == "plan":
            calls = (s.output or {}).get("tool_calls", [])
            detail = ("calls " + ", ".join(c["name"] for c in calls)) if calls else "done"
        else:
            detail = f"status={(s.output or {}).get('status')}"
        rows.append({
            "#": s.n, "step": s.kind, "name": s.name,
            "decided by": "LLM" if s.source == "llm" else "rule",
            "detail": detail, "ok": "✓" if s.ok else "✗",
            "latency (s)": s.latency_s, "tokens in": s.tokens_in, "tokens out": s.tokens_out,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    for s in t.steps:
        if s.kind == "tool" and s.name == "calculate_fine" and s.ok:
            st.success(s.output["result"]["explanation"])
            if s.output.get("corrected_args"):
                st.caption(f"Arguments corrected from the question text: {s.output['corrected_args']}")
        if s.error:
            st.warning(f"Step {s.n} ({s.name}): {s.error}")
    for w in t.warnings:
        st.caption(f"⚠️ {w}")

with tab_json:
    st.json({"answer": a.model_dump(), "trace": t.model_dump()}, expanded=False)
