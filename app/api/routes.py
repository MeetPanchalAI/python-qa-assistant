"""API routes: POST /ask (grounded answer) and GET /health."""

from fastapi import APIRouter, HTTPException, Request

from app.api.schemas import AskRequest, AskResponse, HealthResponse, SourceModel
from app.config import get_settings
from app.core.logging import get_logger
from app.rag.pipeline import RAGPipeline
from app.rag.vectorstore import index_exists

logger = get_logger(__name__)
router = APIRouter()


def _get_pipeline(request: Request) -> RAGPipeline:
    pipeline: RAGPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Index not loaded. Build it with `python -m scripts.ingest`, then restart.",
        )
    return pipeline


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(request: Request) -> HealthResponse:
    ready = getattr(request.app.state, "pipeline", None) is not None and index_exists()
    return HealthResponse(
        status="ok" if ready else "degraded",
        index_ready=ready,
        model=get_settings().llm_model,
    )


@router.post("/ask", response_model=AskResponse, tags=["qa"])
async def ask(request: Request, payload: AskRequest) -> AskResponse:
    pipeline = _get_pipeline(request)
    try:
        result = await pipeline.answer(payload.question, top_k=payload.top_k)
    except Exception as exc:  # noqa: BLE001 — surface a clean 502 to the client
        logger.exception("answer generation failed")
        raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc

    return AskResponse(
        answer=result.answer,
        sources=[SourceModel(**s.__dict__) for s in result.sources],
        model=result.model,
    )
