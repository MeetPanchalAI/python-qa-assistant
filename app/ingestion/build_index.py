"""Build the Chroma vector index from the raw CSVs.

End-to-end: load CSVs -> pair & clean -> chunk -> embed -> persist to Chroma.
Run via `python -m scripts.ingest` (see scripts/ingest.py).
"""

from langchain_chroma import Chroma

from app.config import get_settings
from app.core.logging import get_logger
from app.ingestion.loader import load_answers, load_questions
from app.ingestion.preprocess import build_documents, chunk_documents
from app.rag.embeddings import get_embeddings

logger = get_logger(__name__)


def build_index(batch_size: int = 512) -> int:
    """Build and persist the index. Returns the number of chunks written."""
    settings = get_settings()

    questions = load_questions()
    answers = load_answers()
    documents = build_documents(questions, answers)
    chunks = chunk_documents(documents)

    if not chunks:
        raise RuntimeError("No chunks produced — check the CSV paths and filters.")

    logger.info("embedding + writing %d chunks to %s", len(chunks), settings.chroma_dir)
    store = Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_dir,
    )
    # Write in batches so a large corpus does not balloon memory.
    for start in range(0, len(chunks), batch_size):
        store.add_documents(chunks[start : start + batch_size])
        logger.info("written %d / %d", min(start + batch_size, len(chunks)), len(chunks))

    logger.info("index build complete: %d chunks", len(chunks))
    return len(chunks)
