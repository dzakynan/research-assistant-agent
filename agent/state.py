"""Shared state for the research agent.

LangGraph passes ONE state object between all nodes. Each node returns only the
keys it wants to change. The `messages` key uses the `add_messages` reducer, so
new messages are appended instead of replacing the old ones.

Because we compile the graph with a checkpointer, this whole state is saved
after every step, keyed by `thread_id`. That is how the agent "remembers"
earlier turns, even after the program is restarted.
"""
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class PlanStep(TypedDict):
    """One tool call that the planner wants the researcher to make."""
    tool: str    # "wikipedia_search" or "local_docs_search"
    query: str


class Evidence(TypedDict):
    """One piece of evidence returned by a tool."""
    title: str
    snippet: str
    url: str     # web URL, or a file path for local documents
    tool: str


class ResearchState(TypedDict, total=False):
    # ---- Conversation (persists across turns) ----
    messages: Annotated[list[AnyMessage], add_messages]
    knowledge: list[Evidence]     # all evidence found in earlier turns
    research_log: list[dict]      # one summary row per finished turn
    turn_count: int

    # ---- Per-turn working data (reset by the planner each turn) ----
    topic: str
    decision: Literal["research", "answer_from_memory"]
    plan: list[PlanStep]
    tried: list[str]              # "tool|query" pairs already executed
    evidence: list[Evidence]
    errors: list[str]
    iterations: int
    needs_more: bool              # set by the evaluator, read by the router
