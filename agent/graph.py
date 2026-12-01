"""Builds and compiles the LangGraph.

    START -> planner --(research)--------> researcher -> evaluator --(enough)--> responder -> END
                 \\--(answer_from_memory)------------------^   \\--(need more, max 2 rounds)--> researcher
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

    # The checkpointer saves the state after every node -> memory across turns/restarts.
    return g.compile(checkpointer=checkpointer)
