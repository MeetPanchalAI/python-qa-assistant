"""Prompt construction for grounded answer generation.

The system prompt is deliberately strict: answer *only* from the retrieved
Stack Overflow context, cite the sources used, and admit when the context is
insufficient. This is what keeps answers grounded rather than hallucinated.
"""

from langchain_core.documents import Document

SYSTEM_PROMPT = """You are a Python programming assistant for data-science learners.
Answer the user's question using ONLY the Stack Overflow excerpts provided in the context.

Rules:
- Ground every claim in the context. Do not invent APIs, flags, or behaviour.
- If the context does not contain enough information, say so plainly and suggest
  how the user could rephrase or narrow the question. Do not guess.
- Prefer a short, correct explanation followed by a minimal code example.
- When you use a source, reference it inline as [n] matching the numbered context.
- Keep code idiomatic and runnable.
"""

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


def build_user_prompt(question: str, docs: list[Document]) -> str:
    return (
        f"Context:\n{format_context(docs)}\n\n"
        f"Question: {question}\n\n"
        "Answer (grounded in the context above, with [n] citations):"
    )
