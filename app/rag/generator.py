"""LLM factory (Claude via langchain-anthropic).

`get_llm(model, max_tokens)` returns a cached client per (model, max_tokens) pair,
so the agent's two tiers — a cheap Haiku for routing decisions and a mid-tier
Sonnet for the final answer (see app/config.py) — are each built once and reused.

We pass no `temperature`/`top_p`/`thinking`: those are unnecessary for grounded
Q&A, and omitting them keeps the call valid across every model tier (Opus-family
models reject sampling params outright; Haiku/Sonnet accept them but don't need
them here). To change tiers, set AGENT_MODEL / ANSWER_MODEL in the environment.
"""

from functools import lru_cache

from langchain_anthropic import ChatAnthropic

from app.config import get_settings


@lru_cache
def get_llm(model: str, max_tokens: int) -> ChatAnthropic:
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return ChatAnthropic(
        model=model,
        max_tokens=max_tokens,
        timeout=30,
        max_retries=2,
        api_key=settings.anthropic_api_key,
    )
