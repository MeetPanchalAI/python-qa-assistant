"""A readable trace of what the tutor is thinking, step by step.

Each line is tagged with a short conversation id so concurrent turns stay legible:

    ▶ 5f2c1a  turn · q="How do I read a JSON file?"
    · 5f2c1a  🧠 I'll look up how to read JSON files in Python
    · 5f2c1a  🔎 search → "read json file python"
    · 5f2c1a  📄 5 hit(s) · top: Reading JSON (score 87)
    · 5f2c1a  ✅ ready to answer
    ■ 5f2c1a  answer · confidence=high · grounded · 3 source(s)

These are plain INFO logs, so they obey LOG_LEVEL and the shared formatter.
"""

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig

from app.agent.schemas import TutorAnswer
from app.core.logging import get_logger

logger = get_logger("agent.trace")


def _tag(config: RunnableConfig | None) -> str:
    cid = ((config or {}).get("configurable") or {}).get("thread_id") or "?"
    return cid[:6]


def _shorten(text: str, limit: int = 160) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def turn_start(config: RunnableConfig | None, question: str) -> None:
    logger.info('▶ %s  turn · q="%s"', _tag(config), _shorten(question, 120))


def thinking(config: RunnableConfig | None, text: str) -> None:
    """The agent's free-text reasoning, when it volunteers any."""
    if text and text.strip():
        logger.info("· %s  🧠 %s", _tag(config), _shorten(text))


def searching(config: RunnableConfig | None, queries: list[str]) -> None:
    joined = ", ".join(f'"{q}"' for q in queries)
    logger.info("· %s  🔎 search → %s", _tag(config), joined)


def found(config: RunnableConfig | None, docs: list[Document]) -> None:
    if docs:
        m = docs[0].metadata or {}
        top = f" · top: {m.get('title', '?')} (score {m.get('score', '?')})"
    else:
        top = " · nothing useful"
    logger.info("· %s  📄 %d hit(s)%s", _tag(config), len(docs), top)


def ready(config: RunnableConfig | None) -> None:
    logger.info("· %s  ✅ ready to answer", _tag(config))


def answer_ready(config: RunnableConfig | None, answer: TutorAnswer, n_sources: int) -> None:
    state = (
        "clarify" if answer.needs_clarification
        else "grounded" if answer.grounded
        else "general knowledge"
    )
    logger.info(
        "■ %s  answer · confidence=%s · %s · %d source(s)",
        _tag(config), answer.confidence, state, n_sources,
    )
