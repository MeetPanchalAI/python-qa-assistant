"""LLM answer generator (Claude via langchain-anthropic).

Note on model parameters: claude-opus-4-8 / 4.7 and Fable 5 reject `temperature`,
`top_p`, and fixed `budget_tokens` (they 400). We therefore pass none of those —
just model, max_tokens, and retry/timeout settings. Adaptive thinking is left off
by default, which is correct for a low-latency grounded-Q&A workload. To switch to
a cheaper model (e.g. claude-haiku-4-5), set LLM_MODEL in the environment.
"""

from functools import lru_cache

from langchain_anthropic import ChatAnthropic

from app.config import get_settings


@lru_cache
def get_llm() -> ChatAnthropic:
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return ChatAnthropic(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        timeout=30,
        max_retries=2,
        api_key=settings.anthropic_api_key,
    )
