"""Embedding model factory.

We use a local sentence-transformers model so embedding the corpus (ingestion)
and embedding each query (serving) costs nothing and adds no network latency on
the hot path. Swappable via the EMBEDDING_MODEL env var.
"""

from functools import lru_cache

from app.config import get_settings


@lru_cache
def get_embeddings():
    # Imported lazily: loading sentence-transformers/torch is expensive and only
    # needed when we actually embed (ingestion or a live query), not on import.
    from langchain_huggingface import HuggingFaceEmbeddings

    settings = get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
