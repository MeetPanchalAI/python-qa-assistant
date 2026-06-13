"""Test fixtures.

The tests use a fake pipeline so the suite runs with no Anthropic key, no
embedding model download, and no network — they exercise the API contract and
the wiring, not the LLM itself.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag.pipeline import AnswerResult, Source


class FakePipeline:
    """Stand-in for RAGPipeline that returns deterministic output."""

    async def answer(self, question: str, top_k: int | None = None) -> AnswerResult:
        return AnswerResult(
            answer=f"This is a grounded answer to: {question} [1]",
            sources=[
                Source(
                    question_id=42,
                    title="How to read a JSON file in Python",
                    score=10,
                    url="https://stackoverflow.com/questions/42",
                    snippet="Use json.load(open('f.json')) ...",
                )
            ],
            model="fake-model",
        )


@pytest.fixture
def client_with_index(monkeypatch):
    """Client where the index is 'ready' and a fake pipeline is loaded."""
    monkeypatch.setattr("app.api.routes.index_exists", lambda: True)
    app.state.pipeline = FakePipeline()
    with TestClient(app) as client:
        yield client
    app.state.pipeline = None


@pytest.fixture
def client_no_index(monkeypatch):
    """Client where no index has been built (degraded mode)."""
    monkeypatch.setattr("app.api.routes.index_exists", lambda: False)
    app.state.pipeline = None
    with TestClient(app) as client:
        yield client
