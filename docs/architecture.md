# Architecture

## Overview

A **single agentic tutor** (LangGraph) that answers Python questions grounded in the
Stack Overflow Python Q&A dataset. It is a tutor that *happens to use* Stack Overflow,
not a search engine over it: one reasoning loop with one tool decides when to search,
whether the hits are good enough, whether to search again (capped), and how to teach.

```
                        ┌──────────────────────── Ingestion (offline, one-time) ───────────────────────┐
                        │                                                                               │
  Questions.csv ──┐     │   loader ──▶ preprocess ──▶ chunk ──▶ embed (MiniLM) ──▶ Chroma (persisted)   │
  Answers.csv  ──┘     │   pair Q+top answer, strip HTML                                               │
                        └───────────────────────────────────────────────────────────────────────────────┘
                                                                  │ persisted index (./data/chroma)
                                                                  ▼
  client ──POST /ask {question, conversation_id}──▶ FastAPI ──▶ PythonTutorAgent (LangGraph)

     START ─▶ prepare ─▶ agent ──(tool_calls & under cap?)──▶ search ─▶ agent   (loop, cap MAX_SEARCHES)
                           │                                   (one tool: search_corpus → Chroma top-k)
                           └────────── otherwise ────────────▶ finalize ─▶ END
                                                                  │
                            structured Unblock/Understand/Grow + confidence + grounded + sources

  conversation history persists per conversation_id via the LangGraph SQLite checkpointer
```

## Components

| Layer | Module | Responsibility |
|-------|--------|----------------|
| API | `app/main.py`, `app/api/` | FastAPI app, lifespan-loaded agent, `/ask` + `/health`, Pydantic contract |
| Agent | `app/agent/graph.py` | The StateGraph loop (prepare → agent → search → finalize) + `PythonTutorAgent` |
| Tool | `app/agent/tools.py` | The single `search_corpus` tool over the corpus |
| Prompts/Schema | `app/agent/prompts.py`, `schemas.py` | Tutor reasoning prompt; structured `TutorAnswer` |
| Retrieval | `app/rag/retriever.py`, `vectorstore.py` | Chroma similarity search (top-k) |
| Embeddings | `app/rag/embeddings.py` | Local `all-MiniLM-L6-v2` (free, CPU, no API cost on hot path) |
| Generation | `app/rag/generator.py` | Claude via langchain-anthropic (used for the loop + structured output) |
| Ingestion | `app/ingestion/` | CSV load → HTML clean → Q&A pairing → chunk → embed → persist |
| Config | `app/config.py` | Single source of truth, env-driven (`MAX_SEARCHES`, `CHECKPOINT_DB`, …) |

## Key design decisions

1. **One agent, no extra machinery.** No router, grader, or verifier — intent,
   sufficiency, honesty, scope, and safety judgments all live in the agent's prompt and
   its reasoning over what `search_corpus` returns, exactly as in a human tutor's head.
2. **Bounded reasoning loop.** The agent may search a few times (capped at
   `MAX_SEARCHES`) before it must answer with what it has — no runaway loops.
3. **Real, un-hallucinated citations.** `sources` are derived from the documents the
   agent actually retrieved (deduped), not from the LLM, so citations always map to real
   corpus threads. `grounded` is only true when sources back the answer.
4. **Teaching, not dumping.** Answers are structured as Unblock → Understand → Grow via
   LangGraph's structured-output finalize step, with outdated APIs flagged and modernised.
5. **Conversation memory.** History persists per `conversation_id` via LangGraph's SQLite
   checkpointer; only the transcript carries across turns (per-turn sources are reset).
6. **Local embeddings, hosted generation.** Embeddings run on-device (zero marginal cost,
   no network hop per query); only Claude calls hit Anthropic.
7. **Pre-built persisted index + graceful degradation.** Ingestion is offline; the API
   boots fast. If the index isn't built, the app still boots, `/health` reports
   `degraded`, and `/ask` returns a clear `503`.

## Cost: two-tier models

Each LLM call uses the lightest model that fits it (Opus is avoided entirely):

| Step | Model | Price /1M (in/out) | Why |
|------|-------|--------------------|-----|
| Agent routing/tool decision | `claude-haiku-4-5` | $1 / $5 | Only decides "search vs answer" + emits a query — trivial; small token cap |
| Final taught answer | `claude-sonnet-4-6` | $3 / $15 | Where quality matters; ~40% cheaper than Opus |

Set via `AGENT_MODEL` / `ANSWER_MODEL` (point both at one model for a single tier).
The generator passes only `model` and `max_tokens` — no `temperature`/`top_p`/`thinking`
(unnecessary for grounded Q&A, and keeps calls valid across every tier). `.with_structured_output()`
uses tool-calling, supported on both tiers.

## Scaling (see slide deck)

Async FastAPI + shared clients handle concurrency today. To reach 100+ concurrent
users: run multiple uvicorn workers behind a load balancer, move Chroma to a
managed/served vector DB (e.g. Chroma server, pgvector, or Pinecone), add a
response/embedding cache (Redis) and Anthropic prompt caching for the static
system prompt, and batch/queue generation. Details in `docs/slides-outline.md`.
