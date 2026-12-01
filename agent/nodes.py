"""The four nodes of the graph: planner -> researcher -> evaluator -> responder.

Every node is a plain function: (state) -> dict of state updates.
Each node has two modes:
  * LLM mode  : used when an API key is set (see llm.py)
  * Fallback  : simple rules, so the project runs for anyone, with no key
If the LLM call fails for any reason, we log it and use the fallback (graceful).
"""
import re
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from .llm import get_llm
from .state import Evidence, PlanStep, ResearchState
from .tools import keywords, run_tool

MAX_ITERATIONS = 2      # researcher may run at most this many rounds per question (stops loops)
MIN_EVIDENCE = 2        # evaluator wants at least this many evidence items
KNOWLEDGE_CAP = 40      # max evidence items remembered across turns

# Phrases that mean "use what you already found" (no new research needed)
FOLLOWUP = re.compile(
    r"\b(summar\w*|shorter|simpler|tl;?dr|bullet\w*|rephrase|repeat|"
    r"what did you (say|find)|which sources|what sources|explain (that|this|it) (again|simply))\b", re.I)
PRONOUN = re.compile(r"\b(it|its|that|this|they|them|these|those|there)\b", re.I)


# =========================================================================== #
# 1) PLANNER  - decides WHAT to do and WHICH tools to call
# =========================================================================== #
class _LLMPlanStep(BaseModel):
    tool: Literal["wikipedia_search", "local_docs_search"]
    query: str


class _LLMPlan(BaseModel):
    action: Literal["research", "answer_from_memory"]
    topic: str
    steps: list[_LLMPlanStep]


def _ident(e: Evidence) -> str:
    """Unique id of an evidence item. Several chunks can come from the same file/URL,
    so the URL alone is not enough."""
    return f"{e['url']}|{e['snippet'][:60]}"


def _last_question(state: ResearchState) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return m.content
    return ""


def _heuristic_plan(question: str, prev_topic: str, has_knowledge: bool) -> tuple[str, str, list[PlanStep]]:
    """Rule-based planner. Returns (action, topic, steps)."""
    kws = keywords(question)
    if has_knowledge and FOLLOWUP.search(question):
        return "answer_from_memory", prev_topic, []
    # "How does it persist state?" -> add the previous topic so "it" has a meaning
    if prev_topic and PRONOUN.search(question) and len(kws) <= 6:
        query, topic = f"{prev_topic} {' '.join(kws)}".strip(), prev_topic
    else:
        query = " ".join(kws) or question
        topic = " ".join(kws[:3]) or question
    steps = [PlanStep(tool="wikipedia_search", query=query), PlanStep(tool="local_docs_search", query=query)]
    return "research", topic, steps


def planner_node(state: ResearchState) -> dict:
    question = _last_question(state)
    knowledge = state.get("knowledge", [])
    log = state.get("research_log", [])
    prev_topic = log[-1]["topic"] if log else ""

    action, topic, steps = _heuristic_plan(question, prev_topic, bool(knowledge))

    llm = get_llm()
    if llm is not None:
        try:
            history = "\n".join(f"{m.type}: {m.content[:300]}" for m in state["messages"][-7:-1])
            plan = llm.with_structured_output(_LLMPlan).invoke([
                SystemMessage(content=(
                    "You plan research for a research assistant. Choose action 'research' (needs new facts) "
                    "or 'answer_from_memory' (follow-up like 'summarise that' that earlier evidence can answer). "
                    "For 'research', give 1-3 steps. Tools: wikipedia_search (general facts from the web), "
                    "local_docs_search (our own knowledge-base notes). Write self-contained search queries: "
                    "replace pronouns like 'it' with the real subject from the conversation. "
                    f"Earlier topic: {prev_topic or 'none'}. Evidence from earlier turns exists: {bool(knowledge)}.")),
                HumanMessage(content=f"Conversation so far:\n{history or '(none)'}\n\nNew question: {question}"),
            ])
            action = plan.action if (plan.action == "research" or knowledge) else "research"
            topic = plan.topic or topic
            steps = [PlanStep(tool=s.tool, query=s.query) for s in plan.steps] or steps
        except Exception as exc:  # noqa: BLE001
            print(f"  [planner] LLM failed ({type(exc).__name__}); using rule-based planner")

    return {
        "topic": topic, "decision": action, "plan": steps,
        # reset the per-turn working data
        "evidence": [], "errors": [], "tried": [], "iterations": 0, "needs_more": False,
        "turn_count": state.get("turn_count", 0) + 1,
    }


def route_after_planner(state: ResearchState) -> str:
    """Conditional edge #1: skip research if memory can answer."""
    return "responder" if state["decision"] == "answer_from_memory" else "researcher"


# =========================================================================== #
# 2) RESEARCHER  - executes the planned tool calls
# =========================================================================== #
def researcher_node(state: ResearchState) -> dict:
    evidence = list(state.get("evidence", []))
    errors = list(state.get("errors", []))
    tried = list(state.get("tried", []))
    seen = {_ident(e) for e in evidence}

    for step in state["plan"]:
        key = f"{step['tool']}|{step['query']}"
        if key in tried:
            continue
        tried.append(key)
        results, error = run_tool(step["tool"], step["query"])   # never raises
        if error:
            errors.append(error)
        for item in results:
            ident = _ident(item)
            if ident not in seen:
                seen.add(ident)
                evidence.append(item)

    return {"evidence": evidence, "errors": errors, "tried": tried,
            "iterations": state.get("iterations", 0) + 1}


# =========================================================================== #
# 3) EVALUATOR  - is the evidence good enough? If not, try again (broader)
# =========================================================================== #
def evaluator_node(state: ResearchState) -> dict:
    enough = len(state["evidence"]) >= MIN_EVIDENCE
    out_of_rounds = state["iterations"] >= MAX_ITERATIONS
    if enough or out_of_rounds:
        return {"needs_more": False}

    # Not enough evidence: broaden each query to its 3 strongest words, and try both tools.
    new_plan: list[PlanStep] = []
    for step in state["plan"]:
        short = " ".join(keywords(step["query"])[:3])
        for tool_name in ("wikipedia_search", "local_docs_search"):
            if short and f"{tool_name}|{short}" not in state["tried"]:
                new_plan.append(PlanStep(tool=tool_name, query=short))
    unique = {(s["tool"], s["query"]): s for s in new_plan}
    if not unique:                       # nothing new to try -> stop, answer with what we have
        return {"needs_more": False}
    return {"needs_more": True, "plan": list(unique.values())}


def route_after_evaluator(state: ResearchState) -> str:
    """Conditional edge #2: loop back to research, or write the answer."""
    return "researcher" if state["needs_more"] else "responder"


# =========================================================================== #
# 4) RESPONDER  - writes the final answer WITH sources
# =========================================================================== #
def _merge_knowledge(old: list[Evidence], new: list[Evidence]) -> list[Evidence]:
    merged = {_ident(e): e for e in old}
    for e in new:
        merged[_ident(e)] = e
    return list(merged.values())[-KNOWLEDGE_CAP:]


def _best_sentences(text: str, query: str, n: int = 2) -> str:
    """Pick the n sentences that share the most words with the question (kept in original order)."""
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    q = set(keywords(query))
    ranked = sorted(range(len(sents)), key=lambda i: (-len(q & set(keywords(sents[i]))), i))[:n]
    return " ".join(sents[i] for i in sorted(ranked))


def responder_node(state: ResearchState) -> dict:
    question = _last_question(state)
    topic = state.get("topic", "")
    errors = state.get("errors", [])
    from_memory = state["decision"] == "answer_from_memory"
    # Sources used = this turn's evidence, or (for follow-ups) everything remembered.
    used: list[Evidence] = state.get("knowledge", []) if from_memory else state.get("evidence", [])
    used = used[-8:]

    if not used:
        # Error / empty case: be honest, do not make things up.
        note = f" (Tool problems: {'; '.join(errors)})" if errors else ""
        answer = ("I could not find reliable sources for this, so I will not guess." + note +
                  " Try rephrasing, or check your internet connection.")
        sources_block = ""
    else:
        body = None
        llm = get_llm()
        if llm is not None:
            try:
                evidence_text = "\n".join(f"[{i}] {e['title']}: {e['snippet'][:600]}" for i, e in enumerate(used, 1))
                history = [m for m in state["messages"][-7:-1]]
                reply = llm.invoke([
                    SystemMessage(content=(
                        "You are a careful research assistant. Answer ONLY from the numbered evidence. "
                        "Cite sources inline like [1]. If the evidence does not answer the question, say so. "
                        "Use simple English, max 150 words. Never invent sources.")),
                    *history,
                    HumanMessage(content=f"Evidence:\n{evidence_text}\n\nQuestion: {question}"),
                ])
                body = reply.content if isinstance(reply.content, str) else str(reply.content)
            except Exception as exc:  # noqa: BLE001
                print(f"  [responder] LLM failed ({type(exc).__name__}); using extractive answer")
        if body is None:   # fallback: stitch together the first sentences of each source
            lines = [f"- {_best_sentences(e['snippet'], question)} [{i}]" for i, e in enumerate(used, 1)]
            head = "Here is what I found in my earlier research:" if from_memory else f"Here is what I found about '{topic}':"
            body = head + "\n" + "\n".join(lines)
        if errors:
            body += "\n\n(Note: some tools failed, so this answer may be incomplete.)"
        # The source list is built from real tool results, never written by the LLM.
        sources_block = "\n\nSources:\n" + "\n".join(f"[{i}] {e['title']} - {e['url']}" for i, e in enumerate(used, 1))
        answer = body

    return {
        "messages": [AIMessage(content=answer + sources_block)],
        "knowledge": _merge_knowledge(state.get("knowledge", []), state.get("evidence", [])),
        "research_log": state.get("research_log", []) + [{
            "turn": state.get("turn_count", 0), "topic": topic or (state.get("research_log") or [{}])[-1].get("topic", ""),
            "decision": state["decision"], "sources": len(used), "errors": len(errors)}],
    }
