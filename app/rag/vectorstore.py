"""Chroma vector store access.

A single persisted Chroma collection is shared between ingestion (writes) and
serving (reads). `open_vectorstore` returns a handle to the existing on-disk
collection; `index_exists` lets the API report readiness without loading models.
"""

import os

from app.config import get_settings
from app.rag.embeddings import get_embeddings


def open_vectorstore():
    # Imported lazily so a cheap index_exists() check (and module import) doesn't
    # pull in chromadb/embeddings.
    from langchain_chroma import Chroma

    settings = get_settings()
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_dir,
    )


def index_exists() -> bool:
    """True if a Chroma store has been built on disk (cheap filesystem check)."""
    settings = get_settings()
    return os.path.isdir(settings.chroma_dir) and bool(os.listdir(settings.chroma_dir))
