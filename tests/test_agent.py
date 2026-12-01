"""Agent loop with a scripted planner, a scripted LLM and a stub retriever: no Ollama, no models."""
import json

import pytest

import src.retrieve as retrieval
from src.agent import PlanResponse, ToolCall, find_refs, guess_fine_args, parse_turnover, run_agent
from src.generate import LLMResponse
from src.retrieve import Chunk
from src.telemetry import read_traces

ART5 = Chunk(chunk_id="AIA-Art5-0", doc_id="AIA-Art5", version="consolidated", type="article",
             text="The following AI practices shall be prohibited: inferring emotions in the workplace.")


@pytest.fixture(autouse=True)
def stub_retriever(monkeypatch, tmp_path):
    calls = []

    def fake_retrieve(query, filters=None, k=5):
        calls.append({"query": query, "filters": filters, "k": k})
        return [ART5]

    monkeypatch.setattr(retrieval, "retrieve", fake_retrieve)
    monkeypatch.setenv("TRACE_PATH", str(tmp_path / "traces.jsonl"))
    return calls


class FakeLLM:
    model = "fake-llm"

    def __init__(self, answer: dict):
        self.answer = answer
        self.seen: list[list[dict]] = []

    def chat(self, messages, schema):
        self.seen.append(messages)
        return LLMResponse(content=json.dumps(self.answer), tokens_in=100, tokens_out=20, stop_reason="stop")


class FakePlanner:
    model = "fake-planner"

    def __init__(self, rounds: list[list[ToolCall]]):
        self.rounds = list(rounds)
        self.messages: list[dict] = []

    def plan(self, messages, tools):
        self.messages = messages
        calls = self.rounds.pop(0) if self.rounds else []
        return PlanResponse(tool_calls=calls, tokens_in=50, tokens_out=10, stop_reason="stop",
                            assistant_message={"role": "assistant", "content": ""})

    def tool_message(self, call, content):
        return {"role": "tool", "tool_name": call.name, "content": content}


class BrokenPlanner(FakePlanner):
    def plan(self, messages, tools):
        raise ConnectionError("ollama is down")


def _answer(**over):
    base = {"citations": [{"doc_id": "AIA-Art99", "quote": "whichever is higher"}],
            "legal_basis": ["Article 99(3)"], "answer": "Up to EUR 35 000 000 (Article 99(3)).",
            "obligations": [], "risk_level": "not_applicable", "injection_detected": False, "status": "answered"}
    base.update(over)
    return base


def test_fine_question_planner_calls_tool_with_wrong_turnover_and_it_is_corrected():
    planner = FakePlanner([[ToolCall(name="calculate_fine",
                                     args={"turnover_eur": 200, "infringement": "prohibited_practice"})]])
    llm = FakeLLM(_answer())
    res = run_agent("What's the maximum fine for a company with €200M in turnover?", llm=llm, planner=planner)

    fine_steps = [s for s in res.trace.steps if s.name == "calculate_fine"]
    assert len(fine_steps) == 1 and fine_steps[0].source == "llm"
    assert fine_steps[0].args["turnover_eur"] == 200e6
    assert fine_steps[0].output["corrected_args"]["turnover_eur"]["llm"] == 200
    assert fine_steps[0].output["result"]["max_fine_eur"] == 35_000_000
    # generation saw the tool result first and Article 99 as a citable source
    ids = [c.doc_id for c in res.sources]
    assert ids[0] == "TOOL-FineCalculator" and "AIA-Art99" in ids
    assert res.answer.status == "answered" and res.answer.cited_doc_ids == ["AIA-Art99"]


def test_rules_call_the_fine_tool_when_the_planner_does_not():
    res = run_agent("Maximum fine for a start-up with EUR 5 million turnover that used social scoring?",
                    llm=FakeLLM(_answer()), planner=FakePlanner([[]]))
    fine = next(s for s in res.trace.steps if s.name == "calculate_fine")
    assert fine.source == "rule"
    assert fine.output["result"]["max_fine_eur"] == 350_000  # SME: lower of 35M and 7 % of 5M


def test_planner_down_falls_back_to_rules_and_still_answers(stub_retriever):
    llm = FakeLLM(_answer(citations=[{"doc_id": "AIA-Art5", "quote": "inferring emotions"}],
                          legal_basis=["Article 5(1)(f)"], risk_level="prohibited"))
    res = run_agent("Is emotion recognition in the workplace allowed?", llm=llm, planner=BrokenPlanner([]))
    assert res.answer.status == "answered"
    assert res.trace.steps[0].kind == "plan" and not res.trace.steps[0].ok
    assert [c.name for c in res.trace.tool_calls] == ["search_law"]
    assert stub_retriever[0]["query"] == "Is emotion recognition in the workplace allowed?"


def test_trace_has_the_agreed_fields_and_is_logged(tmp_path):
    planner = FakePlanner([[ToolCall(name="search_law", args={"query": "emotion recognition workplace"})], []])
    res = run_agent("Is emotion recognition in the workplace allowed?",
                    llm=FakeLLM(_answer(citations=[{"doc_id": "AIA-Art5", "quote": "inferring emotions"}],
                                        risk_level="prohibited")),
                    planner=planner)
    t = res.trace
    assert t.tokens_in == 50 + 50 + 100 and t.tokens_out == 10 + 10 + 20  # 2 planner rounds + generation
    assert t.n_tool_calls == 2  # planner search + rule search on the raw question
    assert t.stop_reason == "stop" and t.attempts == 1 and t.cost_usd == 0
    assert t.retrieved_doc_ids == ["AIA-Art5"] and t.cited_doc_ids == ["AIA-Art5"]
    assert [s.kind for s in t.steps] == ["plan", "tool", "plan", "tool", "generate"]
    logged = read_traces(tmp_path / "traces.jsonl")
    assert len(logged) == 1 and logged[0].trace_id == t.trace_id


def test_planner_tool_results_are_sent_back_to_the_planner():
    planner = FakePlanner([[ToolCall(name="lookup_article", args={"ref": "Article 6"})], []])
    run_agent("What does Article 6 say?", llm=FakeLLM(_answer()), planner=planner, log=False)
    tool_msgs = [m for m in planner.messages if m["role"] == "tool"]
    assert tool_msgs and "AIA-Art6" in tool_msgs[0]["content"]


def test_explicit_article_reference_is_looked_up_without_planner():
    res = run_agent("Is a system listed in Annex III high-risk under Article 6?",
                    llm=FakeLLM(_answer()), use_planner=False, log=False)
    looked = [s.args["ref"] for s in res.trace.steps if s.name == "lookup_article"]
    assert looked == ["AIA-AnnexIII", "AIA-Art6"]  # order of appearance in the question
    assert res.trace.planner_model is None


def test_what_changed_questions_search_the_original_text(stub_retriever):
    run_agent("What changed for high-risk dates before the Omnibus?", llm=FakeLLM(_answer()),
              use_planner=False, log=False)
    assert stub_retriever[0]["filters"] == {"version": "any"}


@pytest.mark.parametrize("text, value", [
    ("€200M in turnover", 200e6), ("EUR 1.5 billion", 1.5e9), ("300 000 000 euros", 3e8),
    ("turnover of 50 million", 50e6), ("$2bn", 2e9), ("Article 99 and 2027", None),
])
def test_parse_turnover(text, value):
    assert parse_turnover(text) == value


def test_guess_fine_args():
    assert guess_fine_args("Is emotion recognition allowed?") is None
    assert guess_fine_args("Penalty for an SMC with €100M that breached transparency rules?") == {
        "infringement": "operator_obligations", "company_size": "smc", "turnover_eur": 100e6}
    assert guess_fine_args("Fine for a GPAI provider?")["infringement"] == "gpai"


def test_find_refs_keeps_gdpr_and_ai_act_apart():
    assert find_refs("Is Article 6 linked to Annex III and GDPR Article 22?") == [
        "AIA-Art6", "AIA-AnnexIII", "GDPR-Art22"]
    assert find_refs("What does Article 22 of the GDPR say?") == ["GDPR-Art22"]
