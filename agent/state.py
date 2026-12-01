"""State shared by all nodes.

Each node returns only the keys it changes. `messages` uses the add_messages
reducer, so new messages are appended instead of replacing the old ones.
The checkpointer saves this whole state after every node, per thread_id.
"""
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class PlanStep(TypedDict):
    tool: str     # "wikipedia_search" or "local_docs_search"
    query: str


class Evidence(TypedDict):
    title: str
    snippet: str
    url: str      # web URL, or a file path for local docs
    tool: str


class ResearchState(TypedDict, total=False):
    # kept across turns
    messages: Annotated[list[AnyMessage], add_messages]
    knowledge: list[Evidence]     # evidence from earlier turns
    research_log: list[dict]      # one summary row per turn
    turn_count: int

    # reset by the planner every turn
    topic: str
    decision: Literal["research", "answer_from_memory"]
    plan: list[PlanStep]
    tried: list[str]              # "tool|query" pairs already run
    evidence: list[Evidence]
    errors: list[str]
    iterations: int
    needs_more: bool              # set by the evaluator, read by the router
