"""FastAPI application entry point.

The agentic tutor is built once during lifespan startup and stored on `app.state`
so every request reuses the same embedding model, Chroma handle, Claude client, and
conversation-memory checkpointer. If the index hasn't been built yet, the app still
boots and /health reports `degraded` (so deployments don't crash-loop pre-ingestion).
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent.graph import PythonTutorAgent
from app.api.routes import router
from app.config import get_settings
from app.core.logging import get_logger
from app.rag.vectorstore import index_exists

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = None
    if index_exists():
        try:
            app.state.agent = await PythonTutorAgent.create()
            s = get_settings()
            logger.info(
                "tutor agent loaded (agent=%s, answer=%s)", s.agent_model, s.answer_model
            )
            # Warm the embedding model + Chroma now so the first user query isn't slow
            # (the sentence-transformers model otherwise loads lazily on first search).
            try:
                from app.rag.retriever import build_retriever

                await build_retriever().ainvoke("warmup")
                logger.info("retriever warmed (embeddings + index ready)")
            except Exception:  # noqa: BLE001
                logger.exception("retriever warmup failed (non-fatal)")
        except Exception:  # noqa: BLE001
            logger.exception("failed to load agent; serving in degraded mode")
    else:
        logger.warning("no index found at %s; run ingestion first", get_settings().chroma_dir)
    try:
        yield
    finally:
        if app.state.agent is not None:
            await app.state.agent.aclose()


app = FastAPI(
    title="Python Q&A Assistant",
    description="Agentic tutor that answers Python questions grounded in Stack Overflow Q&A.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)

_STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def root() -> FileResponse:
    """Serve the chat UI."""
    return FileResponse(_STATIC_DIR / "index.html")
