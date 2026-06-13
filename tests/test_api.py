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


def test_ask_returns_grounded_answer(client_with_index):
    resp = client_with_index.post("/ask", json={"question": "How do I read a JSON file?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "grounded answer" in body["answer"]
    assert body["sources"]
    assert body["sources"][0]["url"].startswith("https://stackoverflow.com/")
    assert body["model"] == "fake-model"


def test_ask_validates_short_question(client_with_index):
    resp = client_with_index.post("/ask", json={"question": "x"})
    assert resp.status_code == 422  # fails min_length validation


def test_ask_without_index_returns_503(client_no_index):
    resp = client_no_index.post("/ask", json={"question": "How do I sort a list?"})
    assert resp.status_code == 503
