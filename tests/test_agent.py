"""Tests run fully offline: the web tool is replaced by a fake, no API key needed.
Run with:  pytest -q
"""
import os

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

import agent.nodes as nodes
from agent.graph import build_graph
from agent.tools import local_docs_search, run_tool


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def ask(graph, text, thread="t1"):
    cfg = {"configurable": {"thread_id": thread}}
    out = graph.invoke({"messages": [HumanMessage(content=text)]}, cfg)
    return out, cfg


def test_local_docs_tool_finds_checkpointer_passage():
    res = local_docs_search.invoke({"query": "how does langgraph persist state"})
    assert res and any("checkpointer" in r["snippet"].lower() for r in res)


def test_unknown_tool_is_handled_not_raised():
    results, err = run_tool("does_not_exist", "x")
    assert results == [] and "unknown tool" in err


def test_web_failure_is_handled_and_answer_still_has_sources(monkeypatch):
    monkeypatch.setenv("SIMULATE_WEB_FAILURE", "1")
    monkeypatch.setattr("agent.tools.time.sleep", lambda s: None)   # skip retry delay
    out, _ = ask(build_graph(MemorySaver()), "What is LangGraph and how does it manage state?")
    assert out["errors"], "the tool failure should be recorded in state"
    answer = out["messages"][-1].content
    assert "Sources:" in answer and "docs/langgraph_overview.md" in answer
    assert "some tools failed" in answer


def test_state_persists_across_turns_and_followup_uses_memory(monkeypatch):
    monkeypatch.setenv("SIMULATE_WEB_FAILURE", "1")
    monkeypatch.setattr("agent.tools.time.sleep", lambda s: None)
    graph = build_graph(MemorySaver())
    ask(graph, "What is LangGraph?")
    out, cfg = ask(graph, "Summarize that please")
    assert out["turn_count"] == 2
    assert out["decision"] == "answer_from_memory"      # conditional edge skipped the researcher
    assert len(out["messages"]) == 4                    # 2 questions + 2 answers kept
    assert len(graph.get_state(cfg).values["knowledge"]) >= 1


def test_nothing_found_gives_honest_answer_not_a_guess(monkeypatch):
    monkeypatch.setenv("SIMULATE_WEB_FAILURE", "1")
    monkeypatch.setattr("agent.tools.time.sleep", lambda s: None)
    out, _ = ask(build_graph(MemorySaver()), "zzzqx blorptangle")
    assert "could not find reliable sources" in out["messages"][-1].content


def test_researcher_loop_stops_at_max_iterations(monkeypatch):
    monkeypatch.setenv("SIMULATE_WEB_FAILURE", "1")
    monkeypatch.setattr("agent.tools.time.sleep", lambda s: None)
    out, _ = ask(build_graph(MemorySaver()), "zzzqx blorptangle wumpus")
    assert out["iterations"] <= nodes.MAX_ITERATIONS
