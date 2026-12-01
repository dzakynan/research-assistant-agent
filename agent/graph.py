"""Builds the LangGraph.

START -> planner -> researcher -> evaluator -> responder -> END
          |             ^            |
          |             +------------+   (not enough evidence, max 2 rounds)
          +--> responder               (follow-up question: answer from memory)
"""
from langgraph.graph import END, START, StateGraph

from .nodes import (evaluator_node, planner_node, researcher_node, responder_node,
                    route_after_evaluator, route_after_planner)
from .state import ResearchState


def build_graph(checkpointer=None):
    g = StateGraph(ResearchState)

    g.add_node("planner", planner_node)
    g.add_node("researcher", researcher_node)
    g.add_node("evaluator", evaluator_node)
    g.add_node("responder", responder_node)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route_after_planner,
                            {"researcher": "researcher", "responder": "responder"})
    g.add_edge("researcher", "evaluator")
    g.add_conditional_edges("evaluator", route_after_evaluator,
                            {"researcher": "researcher", "responder": "responder"})
    g.add_edge("responder", END)

    # the checkpointer is what gives the agent memory between turns
    return g.compile(checkpointer=checkpointer)
