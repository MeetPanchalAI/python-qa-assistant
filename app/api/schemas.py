"""Request/response models for the API (the public contract, spec §7)."""

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ..., min_length=3, max_length=2000, examples=["How do I read a JSON file in Python?"]
    )
    conversation_id: str | None = Field(
        default=None,
        description="Pass the id returned by a previous /ask to continue that conversation. "
        "Omit to start a new one (the server returns a fresh id).",
    )


class SourceModel(BaseModel):
    question_id: int | None = None
    title: str
    score: int | None = None
    date: str | None = None
    url: str | None = None
    snippet: str


class AnswerLayers(BaseModel):
    unblock: str
    understand: str
    grow: str


class AskResponse(BaseModel):
    answer: AnswerLayers
    answer_markdown: str = Field(description="The full answer rendered as one markdown string.")
    confidence: Literal["high", "medium", "low"]
    grounded: bool
    sources: list[SourceModel]
    needs_clarification: str | None = None
    conversation_id: str
    model: str


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    model: str
