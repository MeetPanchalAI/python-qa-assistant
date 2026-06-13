"""FastAPI application entry point.

The RAG pipeline is loaded once during the lifespan startup and stored on
`app.state` so every request reuses the same embedding model, Chroma handle, and
Claude client. If the index hasn't been built yet, the app still boots and
/health reports `degraded` (so deployments don't crash-loop pre-ingestion).
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings
from app.core.logging import get_logger
from app.rag.pipeline import RAGPipeline
from app.rag.vectorstore import index_exists

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = None
    if index_exists():
        try:
            app.state.pipeline = RAGPipeline.load()
            logger.info("RAG pipeline loaded (model=%s)", get_settings().llm_model)
        except Exception:  # noqa: BLE001
            logger.exception("failed to load pipeline; serving in degraded mode")
    else:
        logger.warning("no index found at %s; run ingestion first", get_settings().chroma_dir)
    yield


app = FastAPI(
    title="Python Q&A Assistant",
    description="RAG service that answers Python questions grounded in Stack Overflow Q&A.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.get("/", tags=["ops"])
async def root() -> dict:
    return {"service": "python-qa-assistant", "docs": "/docs", "health": "/health"}
