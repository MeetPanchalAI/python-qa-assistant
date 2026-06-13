"""Retriever construction over the Chroma store."""

from langchain_core.vectorstores import VectorStoreRetriever

from app.config import get_settings
from app.rag.vectorstore import open_vectorstore


def build_retriever(top_k: int | None = None) -> VectorStoreRetriever:
    settings = get_settings()
    k = top_k or settings.top_k
    return open_vectorstore().as_retriever(search_kwargs={"k": k})
