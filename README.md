# Python Q&A Assistant 🐍

An **agentic Python tutor** that answers questions **grounded** in the
[Stack Overflow Python Q&A dataset](https://www.kaggle.com/datasets/stackoverflow/pythonquestions),
built with **FastAPI** + **LangGraph** + **Claude**. It's a tutor that *happens to use*
Stack Overflow, not a search engine over it: one agent decides when to search, whether
the hits are good enough, whether to search again, and how to teach.

> **Live demo:** _add your deployed URL here_ → e.g. `https://python-qa-assistant.onrender.com/docs`

---

## How it works

```
Kaggle CSVs ──▶ ingestion (pair Q+top answer, clean, chunk, embed) ──▶ Chroma (persisted)
                                                                              │
client ──POST /ask {question, conversation_id}──▶ FastAPI ──▶ PythonTutorAgent (LangGraph):

   prepare ─▶ agent ──(search again? cap MAX_SEARCHES)──▶ search_corpus ─▶ agent
                 └──────────── ready ────────────▶ finalize ─▶ Unblock / Understand / Grow
```

- **One agent, one tool.** A LangGraph `StateGraph` loop with a single `search_corpus`
  tool — no router/grader/verifier; intent, sufficiency, honesty, scope and safety are
  all the agent's own reasoning.
- **Teaching answers.** Structured as **Unblock → Understand → Grow** with `confidence`,
  a `grounded` flag, and citations derived from the docs actually retrieved (never
  hallucinated).
- **Conversation memory.** Multi-turn chat persisted per `conversation_id` via LangGraph's
  SQLite checkpointer.
- **Local embeddings** (`all-MiniLM-L6-v2`) — free, on-CPU, no API cost per query.
- **Chroma** persisted vector store — built offline, read at serving time.
- **Claude** (`langchain-anthropic`) powers the reasoning loop and the structured answer.

Full design notes in [`docs/architecture.md`](docs/architecture.md).

## Project layout

```
app/
  main.py            # FastAPI app + lifespan-loaded agent
  config.py          # env-driven settings (single source of truth)
  api/               # routes (/ask, /health) + Pydantic schemas
  agent/             # LangGraph loop: graph, state, tools, prompts, schema, sources
  rag/               # embeddings, vectorstore, retriever, prompts, generator
  ingestion/         # CSV loader, HTML cleaning/pairing, index builder
  core/              # logging
scripts/             # ingest.py (build index), smoke_test.py (8+ test queries)
tests/               # pytest API + unit tests, test_queries.md
docs/                # architecture.md, slides-outline.md
Dockerfile, render.yaml, Makefile, .github/workflows/ci.yml
```

## Setup

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env        # then add your ANTHROPIC_API_KEY

# 3. Get the data
#    Download Questions.csv and Answers.csv from the Kaggle dataset into data/raw/
#    https://www.kaggle.com/datasets/stackoverflow/pythonquestions

# 4. Build the vector index (offline, one-time)
python -m scripts.ingest

# 5. Run the API + chat UI
uvicorn app.main:app --reload
#    → http://localhost:8000        (chat interface)
#    → http://localhost:8000/docs   (OpenAPI)
```

A minimal, dependency-free **chat UI** is served at `/` (vanilla HTML/CSS/JS in
`app/static/`): it threads the conversation via `conversation_id` and renders the
agent's Unblock → Understand → Grow answer with confidence, grounding, and sources.

`Makefile` shortcuts: `make install`, `make ingest`, `make run`, `make test`, `make smoke`.

## API

### `POST /ask`
```bash
curl -s -X POST localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question": "How do I read a JSON file in Python?"}' | jq
```
```json
{
  "answer": {
    "unblock": "Use json.load with an open file handle ...",
    "understand": "json.load parses a file object; json.loads parses a string ...",
    "grow": "Prefer a context manager; for large files consider streaming ..."
  },
  "answer_markdown": "## Unblock\n\nUse json.load ...",
  "confidence": "high",
  "grounded": true,
  "sources": [
    {"question_id": 12345, "title": "Reading JSON in Python",
     "score": 87, "date": null, "url": "https://stackoverflow.com/questions/12345",
     "snippet": "..."}
  ],
  "needs_clarification": null,
  "conversation_id": "5f2c...",
  "model": "claude-sonnet-4-6"
}
```

**Multi-turn:** pass the returned `conversation_id` back on the next `/ask` to continue
the conversation (the agent remembers prior turns):
```bash
curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "And how do I write it back?", "conversation_id": "5f2c..."}' | jq
```

### `GET /health`
```json
{ "status": "ok", "index_ready": true, "model": "claude-sonnet-4-6" }
```
Returns `status: "degraded"` if the index hasn't been built yet.

## Testing

```bash
pip install -r requirements-dev.txt
pytest          # API contract + RAG unit tests (no API key / network needed)
make smoke      # fire 8+ diverse queries at a running server
```

The 8+ documented test queries (incl. out-of-scope and ambiguous edge cases) live
in [`tests/test_queries.md`](tests/test_queries.md).

## Deployment

A `Dockerfile` and a Render blueprint (`render.yaml`) are included. The container
honours `$PORT`, so it runs on Render / Railway / Hugging Face Spaces free tiers.
The Chroma index must be available at `/app/data/chroma` (bake into the image or
attach a persistent disk and run ingestion once). See `docs/architecture.md`.

```bash
make docker-build
make docker-run     # mounts ./data/chroma, reads .env
```

## Configuration

All settings are env vars (see [`.env.example`](.env.example)). Key ones:

| Var | Default | Purpose |
|-----|---------|---------|
| `ANTHROPIC_API_KEY` | — | Claude API key (required for generation) |
| `AGENT_MODEL` | `claude-haiku-4-5` | Cheap model for the agent's routing/search decisions |
| `ANSWER_MODEL` | `claude-sonnet-4-6` | Mid-tier model for the taught answer (Opus avoided for cost) |
| `MAX_SEARCHES` | `3` | Cap on `search_corpus` calls per turn |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model |
| `TOP_K` | `4` | Passages retrieved per query |
| `MAX_QUESTIONS` | `20000` | Corpus cap for fast local index builds (`0` = all) |

## Scaling to 100+ concurrent users

Summarised in [`docs/slides-outline.md`](docs/slides-outline.md): async handlers +
multiple uvicorn workers, a served vector DB shared across workers, Redis + Anthropic
prompt caching, streaming responses, and model choice (Haiku) as the cost lever.
