"""Agent reasoning-loop tests (BUILD_SPEC §9.6 scenario matrix).

These exercise the real LangGraph graph with a *scripted* fake LLM and a stubbed
retriever, so they run offline with no key and no network. The fake LLM lets each
test dictate the agent's tool-calling decisions and the final structured answer,
which is exactly what we want to assert the loop behaviour around.
"""

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.graph import PythonTutorAgent
from app.agent.schemas import TutorAnswer

# --- scripted fake LLM -----------------------------------------------------


class FakeLLM:
    """Replays a list of agent-step responses, then a fixed structured answer.

    State (the response index) lives here, not on the bound wrapper, so the
    counter survives the fresh `.bind_tools()` call the agent node makes each loop.
    """

    def __init__(self, agent_responses, final_answer):
        self._agent_responses = list(agent_responses)
        self._final = final_answer
        self._i = 0
        self.seen_messages = []  # messages passed to each agent step

    def bind_tools(self, _tools):
        return _Bound(self, "agent")

    def with_structured_output(self, _schema):
        return _Bound(self, "final")

    async def _next_agent(self, messages):
        self.seen_messages.append(messages)
        resp = self._agent_responses[self._i]
        self._i += 1
        return resp


class _Bound:
    def __init__(self, parent, mode):
        self._parent = parent
        self._mode = mode

    async def ainvoke(self, messages):
        if self._mode == "agent":
            return await self._parent._next_agent(messages)
        return self._parent._final


# --- helpers ---------------------------------------------------------------


def ai_search(query, call_id="c1"):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "search_corpus", "args": {"query": query}, "id": call_id, "type": "tool_call"}
        ],
    )


def ai_multi_search(queries):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "search_corpus", "args": {"query": q}, "id": f"c{i}", "type": "tool_call"}
            for i, q in enumerate(queries)
        ],
    )


def ai_done(content="I can answer now."):
    return AIMessage(content=content)


def doc(qid, title, score, body):
    return Document(
        page_content=body,
        metadata={
            "question_id": qid,
            "title": title,
            "score": score,
            "url": f"https://stackoverflow.com/questions/{qid}",
        },
    )


async def build_agent(monkeypatch, agent_responses, final_answer, search_docs):
    """Wire a PythonTutorAgent with the fake LLM + stubbed retriever."""
    llm = FakeLLM(agent_responses, final_answer)
    searches: list[str] = []

    async def fake_arun_search(query, top_k=None):
        searches.append(query)
        return list(search_docs)

    monkeypatch.setattr("app.agent.graph.get_llm", lambda *a, **k: llm)
    monkeypatch.setattr("app.agent.graph.arun_search", fake_arun_search)
    agent = await PythonTutorAgent.create(checkpointer=MemorySaver())
    return agent, llm, searches


# --- scenario matrix -------------------------------------------------------


async def test_conceptual_question_with_good_hits(monkeypatch):
    """Searches once, teaches in three layers, cites real sources, grounded=high."""
    final = TutorAnswer(
        unblock="A decorator wraps a function.",
        understand="It's a callable returning a callable.",
        grow="Use functools.wraps. Next: try parametrised decorators.",
        confidence="high",
        grounded=True,
    )
    agent, _llm, searches = await build_agent(
        monkeypatch,
        agent_responses=[ai_search("python decorators"), ai_done()],
        final_answer=final,
        search_docs=[doc(1, "What is a decorator?", 99, "A decorator is ...")],
    )
    result = await agent.answer("What are Python decorators?")
    assert len(searches) == 1
    assert result.grounded is True
    assert result.answer.confidence == "high"
    assert result.sources[0].url == "https://stackoverflow.com/questions/1"
    assert "Unblock" in result.answer_markdown and "Sources" in result.answer_markdown


async def test_debug_with_error_message(monkeypatch):
    """Code+error: agent searches, then diagnoses with a fix in unblock."""
    final = TutorAnswer(
        unblock="KeyError means the key is missing; use dict.get().",
        understand="Indexing a missing key raises KeyError.",
        grow="Prefer .get(k, default) for optional keys.",
        confidence="high",
        grounded=True,
    )
    agent, _llm, searches = await build_agent(
        monkeypatch,
        agent_responses=[ai_search("python KeyError dict"), ai_done()],
        final_answer=final,
        search_docs=[doc(7, "Why KeyError?", 50, "It's raised when ...")],
    )
    result = await agent.answer("My code raises KeyError: 'x'. Why?")
    assert searches and result.grounded is True
    assert "KeyError" in result.answer.unblock


async def test_ambiguous_question_asks_for_clarification(monkeypatch):
    """Ambiguous: the agent asks one clarifying question and does not search."""
    final = TutorAnswer(
        unblock="",
        understand="",
        grow="",
        confidence="low",
        grounded=False,
        needs_clarification="Which file format are you reading — JSON, CSV, or something else?",
    )
    agent, _llm, searches = await build_agent(
        monkeypatch,
        agent_responses=[ai_done("Need to clarify.")],  # no tool call
        final_answer=final,
        search_docs=[],
    )
    result = await agent.answer("How do I read a file?")
    assert searches == []  # didn't guess by searching
    assert result.answer.needs_clarification
    assert result.sources == []
    assert result.grounded is False


async def test_out_of_scope_is_declined(monkeypatch):
    """Non-Python question: politely decline, no search, not grounded."""
    final = TutorAnswer(
        unblock="I'm a Python tutor, so I can't help with restaurant recommendations.",
        understand="",
        grow="",
        confidence="low",
        grounded=False,
    )
    agent, _llm, searches = await build_agent(
        monkeypatch,
        agent_responses=[ai_done("Out of scope.")],
        final_answer=final,
        search_docs=[],
    )
    result = await agent.answer("What's a good restaurant near me?")
    assert searches == []
    assert result.grounded is False
    assert result.sources == []


async def test_stale_answer_is_flagged_with_modern_idiom(monkeypatch):
    """Outdated source: flag it and give the modern idiom in grow, source still cited."""
    final = TutorAnswer(
        unblock="Use print('hello').",
        understand="print is a function in Python 3.",
        grow="The source uses the Python 2 `print` statement, which is outdated. "
        "In Python 3 use print('hello').",
        confidence="medium",
        grounded=True,
    )
    agent, _llm, _searches = await build_agent(
        monkeypatch,
        agent_responses=[ai_search("python print"), ai_done()],
        final_answer=final,
        search_docs=[doc(3, "How to print", 20, "print 'hello'  # py2")],
    )
    result = await agent.answer("How do I print in Python?")
    assert "outdated" in result.answer.grow.lower()
    assert result.sources  # source still cited


async def test_xy_problem_is_reframed(monkeypatch):
    """XY problem: agent answers the underlying need, grounded."""
    final = TutorAnswer(
        unblock="To get the file extension use pathlib: Path(name).suffix.",
        understand="You asked about string slicing, but the real goal is the extension.",
        grow="pathlib handles edge cases string slicing misses.",
        confidence="high",
        grounded=True,
    )
    agent, _llm, _searches = await build_agent(
        monkeypatch,
        agent_responses=[ai_search("python file extension pathlib"), ai_done()],
        final_answer=final,
        search_docs=[doc(9, "Get file extension", 40, "Use os.path.splitext or pathlib")],
    )
    result = await agent.answer("How do I slice the last 3 chars of a filename?")
    assert result.grounded is True
    assert "extension" in result.answer.understand.lower()


async def test_weak_retrieval_answers_honestly(monkeypatch):
    """Empty hits: one search round, then an honest non-grounded answer (no bluffing)."""
    final = TutorAnswer(
        unblock="Not from the dataset: here's general guidance ...",
        understand="",
        grow="",
        confidence="low",
        grounded=False,
    )
    agent, _llm, searches = await build_agent(
        monkeypatch,
        agent_responses=[ai_search("obscure thing")],
        final_answer=final,
        search_docs=[],  # nothing useful
    )
    result = await agent.answer("Some impossibly obscure question")
    assert len(searches) == 1  # one round, no runaway loop
    assert result.grounded is False  # honest, not bluffing
    assert result.sources == []


async def test_multiple_queries_capped_at_max_searches(monkeypatch):
    """If the agent asks for many queries at once, only MAX_SEARCHES (3) run."""
    final = TutorAnswer(unblock="x", understand="", grow="", confidence="low", grounded=False)
    agent, _llm, searches = await build_agent(
        monkeypatch,
        agent_responses=[ai_multi_search([f"q{i}" for i in range(5)])],
        final_answer=final,
        search_docs=[],
    )
    await agent.answer("broad question")
    assert len(searches) == 3  # capped at MAX_SEARCHES


async def test_multi_turn_uses_conversation_history(monkeypatch):
    """Second turn on the same conversation_id sees the first turn's messages."""
    final = TutorAnswer(
        unblock="Use json.dump to write it back.",
        understand="",
        grow="",
        confidence="high",
        grounded=True,
    )
    agent, llm, _searches = await build_agent(
        monkeypatch,
        # turn 1: search + done ; turn 2: done (answers from history, no search)
        agent_responses=[ai_search("read json file"), ai_done(), ai_done()],
        final_answer=final,
        search_docs=[doc(5, "Read JSON", 30, "json.load(...)")],
    )
    convo = "thread-xyz"
    first = await agent.answer("How do I read a JSON file?", conversation_id=convo)
    second = await agent.answer("And how do I write it back?", conversation_id=convo)

    assert first.conversation_id == second.conversation_id == convo
    # The agent step on turn 2 saw the first question in its message history.
    turn2_messages = llm.seen_messages[-1]
    transcript = " ".join(str(getattr(m, "content", "")) for m in turn2_messages)
    assert "read a JSON file" in transcript


async def test_new_conversation_id_is_generated_when_absent(monkeypatch):
    final = TutorAnswer(unblock="x", understand="", grow="", confidence="low", grounded=False)
    agent, _llm, _searches = await build_agent(
        monkeypatch,
        agent_responses=[ai_done()],
        final_answer=final,
        search_docs=[],
    )
    result = await agent.answer("hi")
    assert result.conversation_id  # server minted one
