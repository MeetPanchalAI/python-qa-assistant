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

    # --- Anthropic / generation ---
    anthropic_api_key: str = ""
    llm_model: str = "claude-opus-4-8"
    llm_max_tokens: int = 1024

    # --- Embeddings (local sentence-transformers model) ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Vector store ---
    chroma_dir: str = "./data/chroma"
    chroma_collection: str = "python_qa"

    # --- Retrieval ---
    top_k: int = 4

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
