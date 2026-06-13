"""Turn retrieved documents into citable sources (spec §7).

Sources come from what the agent actually retrieved, deduped by question, so the
citations in a response always correspond to real corpus threads.
"""

from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass
class Source:
    question_id: int | None
    title: str
    score: int | None
    date: str | None
    url: str | None
    snippet: str


def _to_source(doc: Document) -> Source:
    meta = doc.metadata or {}
    snippet = doc.page_content.strip()
    return Source(
        question_id=meta.get("question_id"),
        title=meta.get("title", "Untitled"),
        score=meta.get("score"),
        date=meta.get("date"),  # null until ingestion stores creation dates (§4.7, deferred)
        url=meta.get("url"),
        snippet=snippet[:300] + ("…" if len(snippet) > 300 else ""),
    )


def to_sources(docs: list[Document]) -> list[Source]:
    """Map documents to sources, deduped by question_id (keeping first occurrence)."""
    seen: set[int] = set()
    sources: list[Source] = []
    for doc in docs:
        src = _to_source(doc)
        key = src.question_id
        if key is not None and key in seen:
            continue
        if key is not None:
            seen.add(key)
        sources.append(src)
    return sources
