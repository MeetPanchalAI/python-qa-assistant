"""Rendering of retrieved Stack Overflow excerpts into a numbered context block.

`format_context` is the shared way to present retrieved documents to the LLM; the
agent's finalize step (app/agent/prompts.py) reuses it.
"""

from langchain_core.documents import Document

_CONTEXT_TEMPLATE = """[{n}] {title} (score: {score})
{body}
"""


def format_context(docs: list[Document]) -> str:
    """Render retrieved documents into a numbered context block."""
    if not docs:
        return "(no relevant excerpts were retrieved)"
    blocks = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        blocks.append(
            _CONTEXT_TEMPLATE.format(
                n=i,
                title=meta.get("title", "Untitled"),
                score=meta.get("score", "?"),
                body=doc.page_content.strip(),
            )
        )
    return "\n".join(blocks)
