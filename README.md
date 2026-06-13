# Python Q&A Assistant 🐍

A retrieval-augmented generation (RAG) service that answers Python programming
questions, **grounded** in the [Stack Overflow Python Q&A dataset](https://www.kaggle.com/datasets/stackoverflow/pythonquestions)
and built with **FastAPI** + **LangChain** + **Claude**.

> **Live demo:** _add your deployed URL here_ → e.g. `https://python-qa-assistant.onrender.com/docs`

---

## How it works

```
Kaggle CSVs ──▶ ingestion (pair Q+top answer, clean, chunk, embed) ──▶ Chroma (persisted)
                                                                              │
client ──POST /ask──▶ FastAPI ──▶ retrieve top-k ──▶ grounded prompt ──▶ Claude ──▶ answer + sources
```

- **Local embeddings** (`all-MiniLM-L6-v2`) — free, on-CPU, no API cost per query.
- **Chroma** persisted vector store — built offline, read at serving time.
- **Claude** (`langchain-anthropic`) generates the answer, constrained to the
  retrieved context with `[n]` citations.

Full design notes in [`docs/architecture.md`](docs/architecture.md).

## Project layout

```
app/
  main.py            # FastAPI app + lifespan-loaded pipeline
  config.py          # env-driven settings (single source of truth)
  api/               # routes (/ask, /health) + Pydantic schemas
  rag/               # embeddings, vectorstore, retriever, prompts, generator, pipeline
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

# 5. Run the API
uvicorn app.main:app --reload
#    → http://localhost:8000/docs
```

`Makefile` shortcuts: `make install`, `make ingest`, `make run`, `make test`, `make smoke`.

## API

### `POST /ask`
```bash
curl -s -X POST localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question": "How do I read a JSON file in Python?", "top_k": 4}' | jq
```
```json
{
  "answer": "Use json.load with an open file handle ... [1]",
  "sources": [
    {"question_id": 12345, "title": "Reading JSON in Python",
     "score": 87, "url": "https://stackoverflow.com/questions/12345",
     "snippet": "..."}
  ],
  "model": "claude-opus-4-8"
}
```

### `GET /health`
```json
{ "status": "ok", "index_ready": true, "model": "claude-opus-4-8" }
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
| `LLM_MODEL` | `claude-opus-4-8` | Generation model; use `claude-haiku-4-5` for lower cost |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model |
| `TOP_K` | `4` | Passages retrieved per query |
| `MAX_QUESTIONS` | `20000` | Corpus cap for fast local index builds (`0` = all) |

## Scaling to 100+ concurrent users

Summarised in [`docs/slides-outline.md`](docs/slides-outline.md): async handlers +
multiple uvicorn workers, a served vector DB shared across workers, Redis + Anthropic
prompt caching, streaming responses, and model choice (Haiku) as the cost lever.
