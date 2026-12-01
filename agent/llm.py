"""Optional LLM. The agent works WITHOUT a key (rule-based fallback), and gets
smarter planning and answers when a key is set.

Set ONE of these in your environment (or in a .env file):
  ANTHROPIC_API_KEY   (optional: ANTHROPIC_MODEL)
  OPENAI_API_KEY      (optional: OPENAI_MODEL)
"""
import os


def get_llm():
    """Return a LangChain chat model, or None if no API key is configured."""
    if os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"), temperature=0)
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return None
