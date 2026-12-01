# Research Assistant Agent (LangGraph)

A small research agent built with **LangGraph**. You give it a topic or question. It plans, calls tools, checks its evidence, and answers **with sources**. It remembers the conversation across turns, even after you restart the program.

It runs **without any API key** (rule-based mode). If you set an LLM key, the planner and responder use the LLM instead (LLM mode).

## What it does (pre-task checklist)

| Requirement | Where |
|---|---|
| Takes a research topic as input | `main.py` (chat or `--ask`) |
| At least 2 tools | `wikipedia_search` (live web) and `local_docs_search` (document retrieval) in `agent/tools.py` |
| Multi-turn conversation state | `messages`, `knowledge`, `research_log` in `agent/state.py` |
| Provides sources | Source list is built from real tool results in `responder_node` (never written by the LLM) |
| 3+ nodes | `planner`, `researcher`, `evaluator`, `responder` (`agent/nodes.py`) |
| Conditional edges | `route_after_planner` and `route_after_evaluator` |
| State persistence | SQLite checkpointer, keyed by `thread_id` (`main.py`) |
| Error handling | Tool errors are caught, retried once, recorded in state, and the answer says so (`run_tool`) |
| Function calling | Planner outputs tool calls by name; `run_tool` executes them from a registry |

## Graph

```mermaid
graph TD;
    START([start]) --> planner
    planner -. "decision = research" .-> researcher
    planner -. "decision = answer_from_memory" .-> responder
    researcher --> evaluator
    evaluator -. "not enough evidence (max 2 rounds)" .-> researcher
    evaluator -. "enough, or out of rounds" .-> responder
    responder --> END([end])
```

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/dzakynan/research-assistant-agent.git
cd research-assistant-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Optional: LLM mode
```bash
pip install langchain-anthropic        # or: pip install langchain-openai
cp .env.example .env                   # then put ONE key in .env
```

## Run

```bash
python main.py --thread demo            # interactive chat
python main.py --thread demo --ask "What is LangGraph and how does it manage state?"
python main.py --mermaid                # print the graph diagram
pytest -q                               # run tests (offline)
```

In chat: `/state` shows saved state, `/new` starts a new thread, `/quit` exits.

## Demo script (what to show in the video)

Run each command as a **separate process** to prove state is saved on disk:

```bash
python main.py --thread demo --ask "What is LangGraph and how does it manage state?"   # multi-step: plan -> tools -> evaluate -> answer
python main.py --thread demo --ask "How does it persist memory between runs?"         # "it" is resolved from the previous turn
python main.py --thread demo --ask "Summarize that in simple words"                   # answered from memory, researcher skipped
python main.py --thread demo                                                          # then type /state to see saved state
SIMULATE_WEB_FAILURE=1 python main.py --thread err --ask "What is RAG?"               # error case handled gracefully
```

## Project structure

```
agent/state.py    shared state (TypedDict)
agent/tools.py    2 tools + safe tool runner
agent/nodes.py    planner, researcher, evaluator, responder + routing functions
agent/graph.py    builds the StateGraph
agent/llm.py      optional LLM (Anthropic or OpenAI)
docs/             small local knowledge base for the document tool
main.py           CLI with live node trace and SQLite persistence
tests/            offline tests (web tool failure, persistence, loop limit)
WRITEUP.md        architecture, trade-offs, improvements, one challenge
```

## Notes
- `wikipedia_search` needs internet access. If it is blocked, the agent still answers from local docs and says that a tool failed.
- Default LLM model names are in `agent/llm.py`; change them with `ANTHROPIC_MODEL` / `OPENAI_MODEL` if your account uses other models.
