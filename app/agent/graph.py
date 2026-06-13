"""The tutor agent: a single LangGraph reasoning loop with one tool.

    START → prepare → agent → (tool_calls & under cap?) → search → agent
                               └─ otherwise ───────────→ finalize → END

`prepare` resets per-turn scratch. `agent` is the brain (it decides whether to
search, whether hits are enough, and when to answer). `search` runs the one tool
and records real sources. `finalize` produces the structured teaching answer.
Conversation history persists across turns via the checkpointer (keyed by thread_id).
"""

import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from app.agent import trace
from app.agent.prompts import TUTOR_SYSTEM_PROMPT, build_finalize_prompt
from app.agent.schemas import TutorAnswer
from app.agent.sources import Source, to_sources
from app.agent.state import AgentState
from app.agent.tools import arun_search, format_results, search_corpus
from app.config import get_settings
from app.core.logging import get_logger
from app.rag.generator import get_llm

logger = get_logger(__name__)


# --- nodes -----------------------------------------------------------------


def prepare(state: AgentState, config: RunnableConfig) -> dict:
    """Reset per-turn scratch so a new answer's sources don't leak from the last turn."""
    question = state["messages"][-1].content if state["messages"] else ""
    trace.turn_start(config, str(question))
    return {"retrieved": [], "search_count": 0, "final_answer": None}


async def agent(state: AgentState, config: RunnableConfig) -> dict:
    """The reasoning step: decide whether to search again or that we can answer."""
    settings = get_settings()
    # Cheap tier: this step only decides search-vs-answer and emits a short query.
    llm = get_llm(settings.agent_model, settings.agent_max_tokens).bind_tools([search_corpus])
    messages = [SystemMessage(content=TUTOR_SYSTEM_PROMPT), *state["messages"]]
    response = await llm.ainvoke(messages)

    # Narrate the decision: any free-text reasoning, then search-or-answer.
    if isinstance(response.content, str):
        trace.thinking(config, response.content)
    if response.tool_calls:
        trace.searching(config, [c["args"].get("query", "") for c in response.tool_calls])
    else:
        trace.ready(config)
    return {"messages": [response]}


async def search(state: AgentState, config: RunnableConfig) -> dict:
    """Run search_corpus for each requested query; record docs as real sources.

    One search round per turn (the agent may request several queries at once,
    capped at MAX_SEARCHES) — then we go straight to finalize. Keeping it to a
    single round is the main latency win; a weak round is handled gracefully by
    finalize (general-knowledge answer, low confidence)."""
    last = state["messages"][-1]
    cap = get_settings().max_searches
    tool_messages: list[ToolMessage] = []
    new_docs = []
    for call in last.tool_calls[:cap]:
        query = call["args"].get("query", "")
        docs = await arun_search(query)
        trace.found(config, docs)
        new_docs.extend(docs)
        tool_messages.append(
            ToolMessage(content=format_results(docs), tool_call_id=call["id"])
        )
    # Reject any tool calls beyond the cap so no AI(tool_call) is left unanswered.
    for call in last.tool_calls[cap:]:
        tool_messages.append(
            ToolMessage(content="(search budget reached)", tool_call_id=call["id"])
        )
    return {
        "messages": tool_messages,
        "retrieved": state["retrieved"] + new_docs,
        "search_count": len(last.tool_calls[:cap]),
    }


async def finalize(state: AgentState, config: RunnableConfig) -> dict:
    """Produce the structured Unblock→Understand→Grow answer from what we gathered."""
    docs = state["retrieved"]
    last = state["messages"][-1]
    # How we got here decides the history handling:
    #  • from `agent` (no search) → last is a free-form AIMessage; replace it with
    #    the structured answer so history stays clean.
    #  • from `search`           → last is a ToolMessage; the AI(tool_call)+ToolMessage
    #    pair is valid and must stay paired, so keep the full history.
    if isinstance(last, AIMessage):
        convo = state["messages"][:-1]
        cleanup = [RemoveMessage(id=last.id)]
    else:
        convo = state["messages"]
        cleanup = []

    settings = get_settings()
    # Mid tier: the taught answer is the product — quality matters more than cost here.
    prompt = [
        SystemMessage(content=TUTOR_SYSTEM_PROMPT),
        *convo,
        HumanMessage(content=build_finalize_prompt(docs)),
    ]
    max_tokens = settings.answer_max_tokens
    answer: TutorAnswer | None = None
    for attempt in range(2):
        structured_llm = get_llm(settings.answer_model, max_tokens).with_structured_output(
            TutorAnswer
        )
        try:
            answer = await structured_llm.ainvoke(prompt)
            break
        except ValidationError:
            if attempt == 0:
                max_tokens *= 2
                logger.warning(
                    "finalize output truncated at %d tokens, retrying with %d",
                    settings.answer_max_tokens,
                    max_tokens,
                )
                continue
            raise

    sources = to_sources(docs)
    trace.answer_ready(config, answer, len(sources))
    markdown = render_markdown(answer, sources)
    return {
        "final_answer": answer,
        "messages": cleanup + [AIMessage(content=markdown)],
    }


def route_after_agent(state: AgentState, config: RunnableConfig) -> str:
    """Search if the agent asked to; otherwise answer directly."""
    last = state["messages"][-1]
    return "search" if getattr(last, "tool_calls", None) else "finalize"


# --- rendering -------------------------------------------------------------


def render_markdown(answer: TutorAnswer, sources: list[Source]) -> str:
    """Render the structured answer into a single markdown string for simple clients."""
    if answer.needs_clarification:
        parts = [answer.needs_clarification]
    else:
        parts = []
        if answer.unblock:
            parts.append(f"## Unblock\n\n{answer.unblock}")
        if answer.understand:
            parts.append(f"## Understand\n\n{answer.understand}")
        if answer.grow:
            parts.append(f"## Grow\n\n{answer.grow}")
    if sources:
        lines = ["## Sources"]
        for s in sources:
            score = f" — score {s.score}" if s.score is not None else ""
            lines.append(f"- [{s.title}]({s.url}){score}" if s.url else f"- {s.title}{score}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts) if parts else "(no answer produced)"


# --- graph + public agent --------------------------------------------------


def build_graph() -> StateGraph:
    """Build (uncompiled) the tutor StateGraph."""
    g = StateGraph(AgentState)
    g.add_node("prepare", prepare)
    g.add_node("agent", agent)
    g.add_node("search", search)
    g.add_node("finalize", finalize)

    g.add_edge(START, "prepare")
    g.add_edge("prepare", "agent")
    g.add_conditional_edges(
        "agent", route_after_agent, {"search": "search", "finalize": "finalize"}
    )
    g.add_edge("search", "finalize")  # one search round, then teach (low latency)
    g.add_edge("finalize", END)
    return g


@dataclass
class AgentResult:
    answer: TutorAnswer
    answer_markdown: str
    sources: list[Source]
    grounded: bool
    conversation_id: str
    model: str


class PythonTutorAgent:
    """Stateful tutor: compiled graph + conversation memory checkpointer."""

    def __init__(self, graph, saver_cm=None) -> None:
        self._graph = graph
        self._saver_cm = saver_cm  # async context manager to close on shutdown
        self._model = get_settings().answer_model

    @classmethod
    async def create(cls, checkpointer=None) -> "PythonTutorAgent":
        """Compile the agent. Defaults to a persistent SQLite checkpointer; tests can
        inject an in-memory one."""
        if checkpointer is not None:
            return cls(build_graph().compile(checkpointer=checkpointer))

        settings = get_settings()
        Path(settings.checkpoint_db).parent.mkdir(parents=True, exist_ok=True)
        saver_cm = AsyncSqliteSaver.from_conn_string(settings.checkpoint_db)
        saver = await saver_cm.__aenter__()
        return cls(build_graph().compile(checkpointer=saver), saver_cm)

    async def aclose(self) -> None:
        if self._saver_cm is not None:
            await self._saver_cm.__aexit__(None, None, None)

    async def answer(self, question: str, conversation_id: str | None = None) -> AgentResult:
        conversation_id = conversation_id or uuid.uuid4().hex
        config = {"configurable": {"thread_id": conversation_id}}
        started = time.perf_counter()
        result = await self._graph.ainvoke(
            {"messages": [HumanMessage(content=question)]}, config=config
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info("· %s  ⏱ turn finished in %.0f ms", conversation_id[:6], elapsed_ms)

        answer: TutorAnswer = result["final_answer"]
        sources = to_sources(result["retrieved"])
        # The model claims grounded; only honour it if we actually have sources.
        grounded = answer.grounded and len(sources) > 0
        return AgentResult(
            answer=answer,
            answer_markdown=render_markdown(answer, sources),
            sources=sources,
            grounded=grounded,
            conversation_id=conversation_id,
            model=self._model,
        )
