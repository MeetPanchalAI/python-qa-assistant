"""The RAG pipeline: retrieve -> ground -> generate.

`RAGPipeline` is built once at app startup (it holds the loaded embedding model,
the Chroma handle, and the Claude client) and answers questions concurrently via
its async `answer` method.
"""

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import VectorStoreRetriever

from app.config import get_settings
from app.core.logging import get_logger
from app.rag.generator import get_llm
from app.rag.prompts import SYSTEM_PROMPT, build_user_prompt
from app.rag.retriever import build_retriever

logger = get_logger(__name__)


@dataclass
class Source:
    question_id: int | None
    title: str
    score: int | None
    url: str | None
    snippet: str


@dataclass
class AnswerResult:
    answer: str
    sources: list[Source]
    model: str


def _to_source(doc: Document) -> Source:
    meta = doc.metadata or {}
    snippet = doc.page_content.strip()
    return Source(
        question_id=meta.get("question_id"),
        title=meta.get("title", "Untitled"),
        score=meta.get("score"),
        url=meta.get("url"),
        snippet=snippet[:300] + ("…" if len(snippet) > 300 else ""),
    )


class RAGPipeline:
    def __init__(self, retriever: VectorStoreRetriever) -> None:
        self._retriever = retriever
        self._llm = get_llm()
        self._model = get_settings().llm_model

    @classmethod
    def load(cls, top_k: int | None = None) -> "RAGPipeline":
        """Construct from the persisted index. Raises if the index is missing."""
        return cls(build_retriever(top_k=top_k))

    async def answer(self, question: str, top_k: int | None = None) -> AnswerResult:
        retriever = build_retriever(top_k=top_k) if top_k else self._retriever
        docs = await retriever.ainvoke(question)
        logger.info("retrieved %d docs for question=%r", len(docs), question[:80])

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=build_user_prompt(question, docs)),
        ]
        response = await self._llm.ainvoke(messages)
        text = response.content if isinstance(response.content, str) else str(response.content)

        return AnswerResult(
            answer=text.strip(),
            sources=[_to_source(d) for d in docs],
            model=self._model,
        )
