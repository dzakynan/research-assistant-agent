# Write-up: Research Assistant Agent

## 1. Architecture

```mermaid
graph TD;
    START([start]) --> planner
    planner -. "research" .-> researcher
    planner -. "answer_from_memory" .-> responder
    researcher --> evaluator
    evaluator -. "needs_more (max 2 rounds)" .-> researcher
    evaluator -. "enough / out of rounds" .-> responder
    responder --> END([end])
```

- **planner**: reads the new question and the saved history. Chooses `research` or `answer_from_memory`, resolves words like "it" using the previous topic, and outputs a list of tool calls (`tool` + `query`).
- **researcher**: runs the tool calls through `run_tool`. Collects evidence, skips duplicates, records errors.
- **evaluator**: checks if there are at least 2 evidence items. If not, it broadens the queries and sends the graph back to the researcher (maximum 2 rounds).
- **responder**: writes the answer from the evidence and adds a numbered source list. Saves the evidence into long-term `knowledge` for later turns.

**State** (`agent/state.py`) has two groups: *persistent* keys (`messages`, `knowledge`, `research_log`, `turn_count`) and *per-turn* keys (`plan`, `evidence`, `errors`, `iterations`, ...) that the planner resets each turn. A SQLite checkpointer saves the state after every node, keyed by `thread_id`.

## 2. Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Works with no API key (rule-based fallback) | Anyone can run and test it; tests are deterministic and free | Rule-based planning is weaker than an LLM (e.g. pronoun handling is simple) |
| Planner outputs tool calls as structured data; tools run by name from a registry | Simple, testable function calling. Unknown tool names are handled safely | Less flexible than native model tool-calling, which can chain tools mid-reasoning |
| Separate **evaluator** node | Makes the retry loop an explicit, visible decision, and gives a real conditional edge | One extra node; the check is a simple count, not a quality judgement |
| Source list built from tool results, not by the LLM | The model cannot invent a URL | The LLM can still cite `[n]` wrongly; only the list itself is guaranteed real |
| `answer_from_memory` route | Follow-ups ("summarise that") skip new research: faster and cheaper | Heuristic: it may wrongly treat a new question as a follow-up |
| SQLite checkpointer | State survives restarts with no server | Single-user; production would use Postgres |
| Max 2 research rounds | Prevents endless loops | A hard question may stop with weak evidence (the answer says so) |
| Honest "not found" answer | Better than guessing when no evidence exists | Less "helpful" feeling to users |

## 3. What I would improve with more time

1. Use an LLM to judge evidence quality in the evaluator (relevance, conflicts between sources), not just count items.
2. Replace keyword search with embeddings + BM25 hybrid retrieval, and add a real web-search tool (e.g. Tavily) beside Wikipedia.
3. Native tool calling (`bind_tools`) so the model can pick tools step by step (ReAct style), and run tool calls in parallel.
4. Check each claim against its cited source (citation verification) to catch wrong `[n]` references.
5. Human-in-the-loop `interrupt` before expensive or risky steps, plus streaming answers and Postgres persistence.
6. Evaluation set with expected answers, to measure quality when I change prompts or tools.

## 4. One challenge and how I solved it

Challenge: When I tested the question "What is a firewall?", the answer was not good. The first source was the "Great Firewall" article, not the network security one. The agent also printed a raw "may refer to" list, which is a disambiguation page (a Wikipedia page that only lists other pages). When I asked "Summarize that in simple words", the summary was even longer than the first answer.

Solution: I fixed two things, First, in tools.py, the Wikipedia tool now skips pages whose text contains "may refer to". Second, in nodes.py, the answer now uses one short sentence per source, chosen by how well it matches the topic. This made the summary shorter than the first answer

Not solved: The ranking of Wikipedia search is still not under my control, so the first result can sometimes be a wrong article. Also, in rule-based mode the agent can only shorten text, not rewrite it in simpler words. An LLM would do this better, so I list it in the improvements section.
