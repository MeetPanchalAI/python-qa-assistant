"""Request/response models for the API (the public contract)."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, examples=["How do I read a JSON file in Python?"])
    top_k: int | None = Field(
        default=None, ge=1, le=10, description="Override the number of passages retrieved."
    )


class SourceModel(BaseModel):
    question_id: int | None = None
    title: str
    score: int | None = None
    url: str | None = None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceModel]
    model: str


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    model: str
