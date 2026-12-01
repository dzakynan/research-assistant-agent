"""Tools the researcher node can call.

Tool 1: wikipedia_search   -> live web source (free Wikipedia API, no key needed)
Tool 2: local_docs_search  -> document retrieval over the markdown files in ./docs

Both are normal LangChain tools (`@tool`), so they have a name, a description
and an input schema. The planner picks a tool BY NAME, and `run_tool` calls it
safely (errors are caught and returned, never raised into the graph).
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from langchain_core.tools import tool

DOCS_DIR = Path(os.getenv("DOCS_DIR", Path(__file__).resolve().parent.parent / "docs"))

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for",
    "and", "or", "it", "its", "this", "that", "these", "those", "what", "which", "who",
    "how", "why", "when", "where", "does", "do", "did", "can", "could", "should", "would",
    "about", "with", "me", "my", "you", "your", "tell", "explain", "please", "give", "between",
    "from", "as", "at", "by", "i", "we", "they", "them", "there", "has", "have", "had",
}


def keywords(text: str) -> list[str]:
    """Lowercase content words, without stopwords. Used to build search queries."""
    words = re.findall(r"[a-z0-9][a-z0-9\-\+#]*", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


# --------------------------------------------------------------------------- #
# Tool 1: Wikipedia (live web)
# --------------------------------------------------------------------------- #
@tool
def wikipedia_search(query: str) -> list[dict]:
    """Search Wikipedia and return up to 3 short article summaries with URLs."""
    # Lets us demo the error-handling path without turning off the Wi-Fi.
    if os.getenv("SIMULATE_WEB_FAILURE") == "1":
        raise ConnectionError("simulated web failure (SIMULATE_WEB_FAILURE=1)")

    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": query, "gsrlimit": 3, "prop": "extracts|info",
        "exintro": 1, "explaintext": 1, "exsentences": 4, "inprop": "url",
    }
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "ResearchAssistantAgent/1.0 (pre-task demo)"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.load(resp)

    pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    return [
        {"title": p["title"], "snippet": (p.get("extract") or "").strip(),
         "url": p.get("fullurl", ""), "tool": "wikipedia_search"}
        for p in pages if p.get("extract")
    ]


# --------------------------------------------------------------------------- #
# Tool 2: Local document retrieval (simple keyword scoring, no extra libraries)
# --------------------------------------------------------------------------- #
def _load_chunks() -> list[dict]:
    """Split every .md file in DOCS_DIR into paragraphs (our 'chunks')."""
    chunks = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("#")), path.stem)
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if len(para) > 40 and not para.startswith("#"):
                chunks.append({"title": title, "snippet": para, "url": f"docs/{path.name}"})
    return chunks


@tool
def local_docs_search(query: str) -> list[dict]:
    """Search the local knowledge-base documents and return the best 3 passages."""
    # Compare the first 6 letters of each word, so "persist" matches "persistence".
    stem = lambda ws: {w[:6] for w in ws}   # noqa: E731
    q = stem(keywords(query))
    if not q:
        return []
    scored = []
    for c in _load_chunks():
        words = stem(keywords(c["snippet"] + " " + c["title"]))
        score = len(q & words) / (len(q) ** 0.5)   # overlap, lightly normalised
        if score > 0:
            scored.append((score, c))
    scored.sort(key=lambda s: s[0], reverse=True)
    return [{**c, "tool": "local_docs_search"} for _, c in scored[:3]]


# --------------------------------------------------------------------------- #
# Registry + safe runner (this is the "function calling" layer)
# --------------------------------------------------------------------------- #
TOOLS = {t.name: t for t in (wikipedia_search, local_docs_search)}


def run_tool(name: str, query: str, retries: int = 1) -> tuple[list[dict], str | None]:
    """Call a tool by name. Never raises: returns (results, error_message_or_None).

    - Unknown tool name (e.g. the LLM invented one)  -> error message
    - Tool crashes (network down, timeout, ...)      -> retry once, then error message
    """
    if name not in TOOLS:
        return [], f"unknown tool '{name}'"
    error = None
    for attempt in range(retries + 1):
        try:
            return TOOLS[name].invoke({"query": query}), None
        except Exception as exc:  # noqa: BLE001  (we really do want to catch everything here)
            error = f"{name}({query!r}) failed: {type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(0.5)
    return [], error
