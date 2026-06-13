"""The agent's single tool: search_corpus.

The `@tool` object exists to give the LLM the tool's name, description, and argument
schema (so it knows how to call it). Actual execution happens in the graph's `search`
node via `run_search`, which returns the raw `Document` objects so we can both show
them to the agent and record them as real, citable sources.
"""

from langchain_core.documents import Document
from langchain_core.tools import tool

from app.core.logging import get_logger

logger = get_logger(__name__)


@tool
def search_corpus(query: str) -> str:
    """Search the Stack Overflow Python Q&A corpus for relevant question + answer units.

    Use focused keyword queries (e.g. "read json file pandas", not a full sentence).
    Returns the most relevant threads with their title, score, and best answer.
    """
    # The real work runs in the search node (run_search); this body is a fallback
    # used only if the tool is ever invoked directly outside the graph.
    return format_results(run_search(query))


def run_search(query: str, top_k: int | None = None) -> list[Document]:
    """Execute a corpus search and return the retrieved documents (sync)."""
    from app.rag.retriever import build_retriever  # lazy: avoids pulling chroma on import

    docs = build_retriever(top_k=top_k).invoke(query)
    logger.info("search_corpus(%r) -> %d docs", query[:80], len(docs))
    return docs


async def arun_search(query: str, top_k: int | None = None) -> list[Document]:
    """Async corpus search used by the graph's search node."""
    from app.rag.retriever import build_retriever  # lazy: avoids pulling chroma on import

    docs = await build_retriever(top_k=top_k).ainvoke(query)
    logger.info("search_corpus(%r) -> %d docs", query[:80], len(docs))
    return docs


def format_results(docs: list[Document]) -> str:
    """Render retrieved documents as readable text for the agent to reason over."""
    if not docs:
        return "No matching threads were found in the corpus."
    blocks = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        body = doc.page_content.strip()
        body = body[:800] + ("…" if len(body) > 800 else "")
        blocks.append(
            f"[{i}] {meta.get('title', 'Untitled')} "
            f"(score: {meta.get('score', '?')}, url: {meta.get('url', 'n/a')})\n{body}"
        )
    return "\n\n".join(blocks)
