"""Graph state for the tutor agent.

`messages` is the conversation transcript and carries across turns (the LangGraph
checkpointer persists it per conversation_id). `retrieved` and `search_count` are
per-turn scratch: the `prepare` node resets them at the start of every turn so a
new answer's sources never leak in from the previous turn.
"""

from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from app.agent.schemas import TutorAnswer


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    retrieved: list[Document]  # documents gathered by search_corpus this turn
    search_count: int  # how many times search_corpus ran this turn (capped)
    final_answer: TutorAnswer | None  # structured answer produced by the finalize node
