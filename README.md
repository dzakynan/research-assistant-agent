# Research Assistant Agent (LangGraph)

A small research agent built with LangGraph. You ask a question, it plans, calls tools, checks if it found enough, and answers with sources. It remembers the conversation, even after you close the program.

It works without an API key (simple rule-based mode). With an Anthropic or OpenAI key, the planner and the answer writer use an LLM instead.

## How it works

```mermaid
graph TD;
    START([start]) --> planner
    planner -. "research" .-> researcher
    planner -. "answer_from_memory" .-> responder
    researcher --> evaluator
    evaluator -. "not enough evidence (max 2 rounds)" .-> researcher
    evaluator -. "enough" .-> responder
    responder --> END([end])
```

- **planner**: decides to research or to answer from memory, and picks the tool calls.
- **researcher**: runs the tools (`wikipedia_search`, `local_docs_search`). Tool errors are caught and saved in the state.
- **evaluator**: checks if there are at least 2 pieces of evidence. If not, it tries again with broader queries.
- **responder**: writes the answer and the numbered source list.

State is saved to a SQLite file after every node, per `thread_id`. Using the same `--thread` name again loads the old conversation.

## Setup

Needs Python 3.10+.

```bash
git clone https://github.com/dzakynan/research-assistant-agent.git
cd research-assistant-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional, for LLM mode: `pip install langchain-anthropic` (or `langchain-openai`), then copy `.env.example` to `.env` and add one key.

## Run

```bash
python main.py --thread demo                 # chat (type /state to see saved state, /quit to exit)
python main.py --thread demo --ask "What is enterprise resource planning?"
python main.py --mermaid                     # print the graph diagram
pytest -q                                    # tests, no internet needed
```

## Demo

Each command below is a separate run, so the memory comes from the saved file, not from the running program:

```bash
python main.py --thread demo --ask "What is enterprise resource planning?"
python main.py --thread demo --ask "How does it relate to WMS and MES?"
python main.py --thread demo --ask "Summarize that in simple words"
SIMULATE_WEB_FAILURE=1 python main.py --thread err --ask "What is RAG?"
```

The last one fakes a web failure. The agent still answers from the local notes and says that a tool failed.

## Files

```
agent/state.py    the shared state
agent/tools.py    the two tools and the safe tool runner
agent/nodes.py    the four nodes and the routing functions
agent/graph.py    connects the nodes
agent/llm.py      optional LLM
docs/             local notes used by the document search tool
main.py           terminal chat
tests/            offline tests
WRITEUP.md        design notes
```

## Known limits

- In rule-based mode, "summarize" only shortens the sources. It cannot rewrite them in simpler words (LLM mode can).
- Wikipedia search ranking is not always what you want (for example "firewall" can return the Great Firewall first).
- Wikipedia needs internet. If it is blocked, the agent uses the local notes only.
- Default model names are in `agent/llm.py`. Change them with `ANTHROPIC_MODEL` or `OPENAI_MODEL` if needed.
