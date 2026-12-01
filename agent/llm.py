"""Optional LLM. Without an API key the agent uses its simple rule-based fallback.

Set one of ANTHROPIC_API_KEY or OPENAI_API_KEY (see .env.example).
"""
import os


def get_llm():
    """Return a chat model if a key is set, otherwise None."""
    if os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"), temperature=0)
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return None
