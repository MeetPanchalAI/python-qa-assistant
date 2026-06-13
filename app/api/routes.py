"""API routes: POST /ask (agentic tutor answer) and GET /health."""

from fastapi import APIRouter, HTTPException, Request

from app.agent.graph import PythonTutorAgent
from app.api.schemas import (
    AnswerLayers,
    AskRequest,
    AskResponse,
    HealthResponse,
    SourceModel,
)
from app.config import get_settings
from app.core.logging import get_logger
from app.rag.vectorstore import index_exists

logger = get_logger(__name__)
router = APIRouter()


def _get_agent(request: Request) -> PythonTutorAgent:
    agent: PythonTutorAgent | None = getattr(request.app.state, "agent", None)
    if agent is None:
        raise HTTPException(
            status_code=503,
            detail="Index not loaded. Build it with `python -m scripts.ingest`, then restart.",
        )
    return agent


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(request: Request) -> HealthResponse:
    ready = getattr(request.app.state, "agent", None) is not None and index_exists()
    return HealthResponse(
        status="ok" if ready else "degraded",
        index_ready=ready,
        model=get_settings().answer_model,
    )


@router.post("/ask", response_model=AskResponse, tags=["qa"])
async def ask(request: Request, payload: AskRequest) -> AskResponse:
    agent = _get_agent(request)
    try:
        result = await agent.answer(payload.question, conversation_id=payload.conversation_id)
    except Exception as exc:  # noqa: BLE001 — surface a clean 502 to the client
        logger.exception("answer generation failed")
        raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc

    ans = result.answer
    return AskResponse(
        answer=AnswerLayers(unblock=ans.unblock, understand=ans.understand, grow=ans.grow),
        answer_markdown=result.answer_markdown,
        confidence=ans.confidence,
        grounded=result.grounded,
        sources=[SourceModel(**s.__dict__) for s in result.sources],
        needs_clarification=ans.needs_clarification,
        conversation_id=result.conversation_id,
        model=result.model,
    )
