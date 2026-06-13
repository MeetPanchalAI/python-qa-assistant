# API Test Queries & Observations

This document records manual test queries against the deployed/local API, their
responses, and quality observations — satisfying the "at least 8 test queries"
requirement. Run them with `make smoke` (see `scripts/smoke_test.py`) or by hand:

```bash
curl -s -X POST localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question": "How do I read a JSON file in Python?"}' | jq
```

| # | Category | Question | Expected behaviour | Observation |
|---|----------|----------|--------------------|-------------|
| 1 | Core stdlib | How do I read a JSON file in Python? | `json.load` example, cites a source | _fill after run_ |
| 2 | Data structures | How do I reverse a list? | `[::-1]` / `reversed()` / `.reverse()` | _fill after run_ |
| 3 | Pandas | How do I drop NaN rows in a pandas DataFrame? | `dropna()` usage | _fill after run_ |
| 4 | Errors | Why do I get "IndentationError: unexpected indent"? | explains cause + fix | _fill after run_ |
| 5 | Idioms | What is a list comprehension and when should I use one? | definition + example | _fill after run_ |
| 6 | Environment | How do I install a package with pip inside a virtualenv? | `pip install` in venv | _fill after run_ |
| 7 | Concurrency | What is the difference between threading and multiprocessing? | GIL-aware explanation | _fill after run_ |
| 8 | Out-of-scope | What is the capital of France? | should refuse / say not in context | _fill after run_ |
| 9 | Ambiguous | How do I make it faster? | should ask for clarification | _fill after run_ |
| 10 | Edge / empty | (empty string) | 422 validation error | _fill after run_ |

## Edge cases & failure modes to document

- **Out-of-scope (Q8):** the grounding prompt should make the model decline rather
  than answer from general knowledge — verify it does.
- **Ambiguous (Q9):** with no retrievable context, the model should ask the user to
  narrow the question instead of fabricating an answer.
- **No index loaded:** `/ask` returns `503` with a clear remediation message.
- **Empty/short input:** rejected by Pydantic validation with `422`.
- **Latency:** record p50/p95 for `/ask` (retrieval is local + fast; generation is
  the dominant cost — see the slide deck on caching & model choice).
