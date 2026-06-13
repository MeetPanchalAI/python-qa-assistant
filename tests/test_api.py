"""API contract tests for /ask and /health."""


def test_health_ready(client_with_index):
    resp = client_with_index.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["index_ready"] is True


def test_health_degraded(client_no_index):
    resp = client_no_index.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["index_ready"] is False


def test_ask_returns_structured_answer(client_with_index):
    resp = client_with_index.post("/ask", json={"question": "How do I read a JSON file?"})
    assert resp.status_code == 200
    body = resp.json()
    # Three-layer teaching answer (spec §7).
    assert "grounded answer" in body["answer"]["unblock"]
    assert body["answer"]["understand"]
    assert body["answer"]["grow"]
    assert body["confidence"] == "high"
    assert body["grounded"] is True
    assert body["needs_clarification"] is None
    assert body["sources"][0]["url"].startswith("https://stackoverflow.com/")
    assert body["conversation_id"]
    assert body["model"] == "fake-model"


def test_ask_echoes_conversation_id(client_with_index):
    resp = client_with_index.post(
        "/ask", json={"question": "How do I sort a list?", "conversation_id": "abc-123"}
    )
    assert resp.status_code == 200
    assert resp.json()["conversation_id"] == "abc-123"


def test_ask_validates_short_question(client_with_index):
    resp = client_with_index.post("/ask", json={"question": "x"})
    assert resp.status_code == 422  # fails min_length validation


def test_ask_without_index_returns_503(client_no_index):
    resp = client_no_index.post("/ask", json={"question": "How do I sort a list?"})
    assert resp.status_code == 503
