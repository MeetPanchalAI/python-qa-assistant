# Slide Deck Outline (max 10 slides)

A skeleton you can drop into Google Slides / PowerPoint. One bullet block per slide.

### 1. Title
Python Q&A Assistant — Grounded RAG over Stack Overflow. Your name, date, live URL.

### 2. Problem
Learners need accurate, *grounded* Python answers. Ungrounded LLMs hallucinate APIs.
Goal: answer any Python question with citations to real Q&A.

### 3. What I built
- FastAPI service: `POST /ask`, `GET /health`
- RAG pipeline (LangChain): retrieve → ground → generate
- Local embeddings (MiniLM) + Chroma vector store + Claude generation
- Tests, Docker, CI, deployed live link

### 4. Architecture diagram
Use the diagram from `docs/architecture.md` (ingestion offline → persisted Chroma →
API retrieves top-k → grounded prompt → Claude → answer + sources).

### 5. Key design decisions
- Local embeddings / hosted generation → low, predictable per-query cost
- Pre-built persisted index → fast boot, no corpus embedding at request time
- Strict grounding prompt + returned sources → trust, no hallucination
- Graceful degradation (degraded /health, 503 on missing index)

### 6. Data & ingestion
- Kaggle SO Python Q&A (Questions + Answers CSVs)
- Pair each question with its top-scored answer, strip HTML, chunk (1200/150)
- Embed with MiniLM, persist to Chroma. Configurable corpus cap for fast rebuilds.

### 7. Testing & quality
- API contract tests (pytest + FastAPI TestClient, no network/key needed)
- RAG unit tests (HTML cleaning, prompt/context building)
- 8+ documented smoke queries incl. out-of-scope + ambiguous edge cases
- CI runs lint + tests on every push

### 8. Scaling to 100+ concurrent users
- **Latency:** async handlers; retrieval is local+fast, generation dominates →
  stream responses, tune `max_tokens`.
- **Async calls:** non-blocking Anthropic calls (`ainvoke`); multiple uvicorn workers
  behind a load balancer / autoscaler.
- **Database:** move from embedded Chroma to a served vector DB (Chroma server,
  pgvector, Pinecone) so all workers share one index.
- **Caching:** Redis cache for repeated questions; Anthropic **prompt caching** for
  the static system prompt; cache query embeddings.
- **Cost:** MiniLM embeddings are free; generation is the cost driver →
  use `claude-haiku-4-5` for volume, prompt caching, and cap `top_k`/`max_tokens`.

### 9. Trade-offs & limitations
- Single top answer per question (recall vs. precision); no reranking yet.
- Embedded Chroma is single-node; fine for demo, not for HA.
- No auth/rate-limiting on the demo endpoint.

### 10. What's next
Reranking (cross-encoder), hybrid (BM25 + dense) retrieval, eval harness
(faithfulness/answer-relevance), streaming responses, auth + rate limits.
