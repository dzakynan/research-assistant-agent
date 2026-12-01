"""Chat with the research agent in the terminal.

    python main.py --thread demo                       # interactive chat
    python main.py --thread demo --ask "What is ERP?"  # one question, then exit
    python main.py --mermaid                           # print the graph diagram

Same --thread name = same memory, even after restarting the program.
Chat commands: /state  /new  /quit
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
    """Print one line per node so you can see the graph running."""
    if node == "planner":
        print(f"  -> planner     decision={delta['decision']}  topic='{delta['topic']}'")
        for step in delta["plan"]:
            print(f"                 plan: {step['tool']}({step['query']!r})")
    elif node == "researcher":
        print(f"  -> researcher  round {delta['iterations']}: {len(delta['evidence'])} evidence item(s) total")
        for err in delta["errors"]:
            print(f"                 ERROR handled: {err}")
    elif node == "evaluator":
        retry = "  (retrying with broader queries)" if delta["needs_more"] else ""
        print(f"  -> evaluator   needs_more={delta['needs_more']}{retry}")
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
        print(f"  turn {row['turn']}: topic='{row['topic']}' decision={row['decision']} "
              f"sources={row['sources']} errors={row['errors']}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph research assistant")
    parser.add_argument("--thread", default="default", help="conversation id")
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
        has_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
        mode = "LLM mode" if has_key else "rule-based mode (no API key)"
        print(f"Research assistant ready - {mode}. Thread: '{thread}'")

        if args.ask:
            print(f"\nYou: {args.ask}")
            print("\n" + ask(graph, args.ask, thread))
            return

        print("Ask a research question. Commands: /state  /new  /quit\n")
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                continue
            if question == "/quit":
                break
            if question == "/state":
                show_state(graph, thread)
            elif question == "/new":
                thread = f"thread-{uuid.uuid4().hex[:6]}"
                print(f"New thread: '{thread}'\n")
            else:
                print("\n" + ask(graph, question, thread) + "\n")


if __name__ == "__main__":
    main()
