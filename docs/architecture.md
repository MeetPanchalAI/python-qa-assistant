# Architecture

## Overview

A retrieval-augmented generation (RAG) service that answers Python questions
grounded in the Stack Overflow Python Q&A dataset.

```
                        ┌──────────────────────── Ingestion (offline, one-time) ───────────────────────┐
                        │                                                                               │
  Questions.csv ──┐     │   loader ──▶ preprocess ──▶ chunk ──▶ embed (MiniLM) ──▶ Chroma (persisted)   │
  Answers.csv  ──┘     │   pair Q+top answer, strip HTML                                               │
                        └───────────────────────────────────────────────────────────────────────────────┘
                                                                  │ persisted index (./data/chroma)
                                                                  ▼
  client ──HTTP POST /ask──▶ FastAPI ──▶ RAGPipeline ──▶ retriever (Chroma top-k)
                                                  │
                                                  ├──▶ prompt builder (grounding + citations)
                                                  │
                                                  └──▶ Claude (langchain-anthropic) ──▶ grounded answer + sources
```

## Components

| Layer | Module | Responsibility |
|-------|--------|----------------|
| API | `app/main.py`, `app/api/` | FastAPI app, lifespan-loaded pipeline, `/ask` + `/health`, Pydantic contract |
| Pipeline | `app/rag/pipeline.py` | Orchestrates retrieve → ground → generate; returns answer + sources |
| Retrieval | `app/rag/retriever.py`, `vectorstore.py` | Chroma similarity search (top-k) |
| Embeddings | `app/rag/embeddings.py` | Local `all-MiniLM-L6-v2` (free, CPU, no API cost on hot path) |
| Generation | `app/rag/generator.py`, `prompts.py` | Claude via langchain-anthropic; strict grounding prompt |
| Ingestion | `app/ingestion/` | CSV load → HTML clean → Q&A pairing → chunk → embed → persist |
| Config | `app/config.py` | Single source of truth, env-driven |

## Key design decisions

1. **Local embeddings, hosted generation.** Embeddings run on-device (zero
   marginal cost, no network hop per query); only the final generation call hits
   Anthropic. This keeps per-query cost and latency low and predictable.
2. **Pre-built persisted index.** Ingestion is a separate offline step. The API
   boots fast and only reads the index — no embedding of the corpus at request time.
3. **Strict grounding.** The system prompt forbids answering outside the retrieved
   context and requires `[n]` citations, which is what makes answers *grounded*
   rather than free-form generation. Sources are returned to the client for trust.
4. **Graceful degradation.** If the index isn't built, the app still boots and
   `/health` reports `degraded`; `/ask` returns a clear `503`. No crash loop.
5. **Pipeline loaded once.** The embedding model, Chroma handle, and Claude client
   are created at startup and shared across requests (async handlers → concurrency).

## Model-parameter note

`claude-opus-4-8` (and 4.7 / Fable 5) reject `temperature`, `top_p`, and fixed
`budget_tokens`. The generator passes none of them — only `model` and `max_tokens`.
Switching `LLM_MODEL` to `claude-haiku-4-5` is the cost/latency lever.

## Scaling (see slide deck)

Async FastAPI + shared clients handle concurrency today. To reach 100+ concurrent
users: run multiple uvicorn workers behind a load balancer, move Chroma to a
managed/served vector DB (e.g. Chroma server, pgvector, or Pinecone), add a
response/embedding cache (Redis) and Anthropic prompt caching for the static
system prompt, and batch/queue generation. Details in `docs/slides-outline.md`.
