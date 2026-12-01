"""Command-line chat for the research agent.

Examples
  python main.py                          # interactive chat, thread "default"
  python main.py --thread demo            # same thread name later = same memory (even after restart)
  python main.py --thread demo --ask "What is LangGraph?"     # one question, then exit
  python main.py --mermaid                # print the graph as a Mermaid diagram

In chat:  /state  show saved state   /new  start a fresh thread   /quit  exit
"""
import argparse
import os
import uuid

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.graph import build_graph

load_dotenv()


def print_trace(node: str, delta: dict) -> None:
    """Show what each node did, so you can SEE the graph running (good for the demo video)."""
    if node == "planner":
        print(f"  -> planner     decision={delta['decision']}  topic='{delta['topic']}'")
        for s in delta["plan"]:
            print(f"                 plan: {s['tool']}({s['query']!r})")
    elif node == "researcher":
        print(f"  -> researcher  round {delta['iterations']}: {len(delta['evidence'])} evidence item(s) total")
        for e in delta["errors"]:
            print(f"                 ERROR handled: {e}")
    elif node == "evaluator":
        print(f"  -> evaluator   needs_more={delta['needs_more']}" + ("  (retrying with broader queries)" if delta["needs_more"] else ""))
    elif node == "responder":
        print("  -> responder   writing answer")


def ask(graph, question: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    for update in graph.stream({"messages": [HumanMessage(content=question)]}, config, stream_mode="updates"):
        for node, delta in update.items():
            print_trace(node, delta)
    return graph.get_state(config).values["messages"][-1].content


def show_state(graph, thread_id: str) -> None:
    values = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    print(f"\n[thread '{thread_id}']  turns={values.get('turn_count', 0)}  "
          f"messages={len(values.get('messages', []))}  remembered_sources={len(values.get('knowledge', []))}")
    for row in values.get("research_log", []):
        print(f"  turn {row['turn']}: topic='{row['topic']}' decision={row['decision']} sources={row['sources']} errors={row['errors']}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph research assistant")
    parser.add_argument("--thread", default="default", help="conversation id (same id = same memory)")
    parser.add_argument("--ask", help="ask one question and exit")
    parser.add_argument("--db", default=os.getenv("AGENT_DB", "agent_state.db"), help="SQLite file for saved state")
    parser.add_argument("--mermaid", action="store_true", help="print the graph as Mermaid and exit")
    args = parser.parse_args()

    if args.mermaid:
        print(build_graph().get_graph().draw_mermaid())
        return

    with SqliteSaver.from_conn_string(args.db) as checkpointer:
        graph = build_graph(checkpointer)
        thread = args.thread
        mode = "LLM mode" if (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")) else "rule-based mode (no API key)"
        print(f"Research assistant ready - {mode}. Thread: '{thread}'")

        if args.ask:
            print(f"\nYou: {args.ask}")
            print("\n" + ask(graph, args.ask, thread))
            return

        print("Ask a research question. Commands: /state  /new  /quit\n")
        while True:
            try:
                q = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            if q == "/quit":
                break
            if q == "/state":
                show_state(graph, thread)
            elif q == "/new":
                thread = f"thread-{uuid.uuid4().hex[:6]}"
                print(f"Started new thread '{thread}'\n")
            else:
                print("\n" + ask(graph, q, thread) + "\n")


if __name__ == "__main__":
    main()
