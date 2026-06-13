"""Test fixtures.

The API tests use a fake agent so the suite runs with no Anthropic key, no
embedding-model download, and no network — they exercise the API contract and the
wiring, not the LLM. The agent's own reasoning loop is tested in test_agent.py with
a scripted fake LLM.
"""

import pytest
from fastapi.testclient import TestClient

from app.agent.graph import AgentResult
from app.agent.schemas import TutorAnswer
from app.agent.sources import Source
from app.main import app


class FakeAgent:
    """Stand-in for PythonTutorAgent returning deterministic output."""

    async def answer(self, question: str, conversation_id: str | None = None) -> AgentResult:
        answer = TutorAnswer(
            unblock=f"This is a grounded answer to: {question}",
            understand="The concept underneath.",
            grow="Idiomatic version and a next step.",
            confidence="high",
            grounded=True,
            needs_clarification=None,
        )
        sources = [
            Source(
                question_id=42,
                title="How to read a JSON file in Python",
                score=10,
                date=None,
                url="https://stackoverflow.com/questions/42",
                snippet="Use json.load(open('f.json')) ...",
            )
        ]
        return AgentResult(
            answer=answer,
            answer_markdown="## Unblock\n\n...",
            sources=sources,
            grounded=True,
            conversation_id=conversation_id or "test-convo",
            model="fake-model",
        )

    async def aclose(self) -> None:
        pass


@pytest.fixture
def client_with_index(monkeypatch):
    """Client where the index is 'ready' and a fake agent is loaded.

    We force the lifespan to skip loading a real agent (patch app.main.index_exists
    to False) so the suite stays hermetic even if a real ./data/chroma exists, then
    inject the fake and make the routes report 'ready'."""
    monkeypatch.setattr("app.main.index_exists", lambda: False)
    monkeypatch.setattr("app.api.routes.index_exists", lambda: True)
    with TestClient(app) as client:
        app.state.agent = FakeAgent()
        yield client
    app.state.agent = None


@pytest.fixture
def client_no_index(monkeypatch):
    """Client where no index has been built (degraded mode)."""
    monkeypatch.setattr("app.main.index_exists", lambda: False)
    monkeypatch.setattr("app.api.routes.index_exists", lambda: False)
    with TestClient(app) as client:
        app.state.agent = None
        yield client
