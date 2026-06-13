"""Centralised, environment-driven configuration.

Every tunable lives here so the rest of the codebase never reads os.environ
directly. Settings are cached, so `get_settings()` is cheap to call anywhere.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Anthropic / generation (two-tier, cost-optimised) ---
    # The agent's reasoning/routing step only decides "search again or answer" and
    # emits a short query — a trivial task, so it runs on the cheapest model with a
    # small token cap. The final teaching answer is where quality matters, so it
    # runs on a mid-tier model. Opus is deliberately avoided (5x the cost of Haiku,
    # ~1.7x of Sonnet) — set both to the same model if you prefer one tier.
    anthropic_api_key: str = ""
    agent_model: str = "claude-haiku-4-5"     # $1/$5 per 1M — routing/tool decisions
    agent_max_tokens: int = 256               # step 1 only emits a tool call or "ready"
    answer_model: str = "claude-sonnet-4-6"   # $3/$15 per 1M — the taught answer
    answer_max_tokens: int = 4096

    # --- Embeddings (local sentence-transformers model) ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Vector store ---
    chroma_dir: str = "./data/chroma"
    chroma_collection: str = "python_qa"

    # --- Retrieval ---
    top_k: int = 4

    # --- Agent loop ---
    max_searches: int = 3  # cap on search_corpus calls per turn (§1: "cap at ~2-3 tries")

    # --- Conversation memory (LangGraph checkpointer) ---
    checkpoint_db: str = "./data/conversations.sqlite"

    # --- Ingestion ---
    questions_csv: str = "./data/raw/Questions.csv"
    answers_csv: str = "./data/raw/Answers.csv"
    max_questions: int = 20000
    min_answer_score: int = 1

    # --- App ---
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
