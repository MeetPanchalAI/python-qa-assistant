"""The structured teaching answer the agent emits (spec §7).

This is the shape the `finalize` node produces via `.with_structured_output()`.
`sources` are NOT part of this model: they are derived from the documents the
agent actually retrieved (state["retrieved"]), so citations are always real and
can't be hallucinated by the LLM.
"""

from typing import Literal

from pydantic import BaseModel, Field


class TutorAnswer(BaseModel):
    """The three-layer teaching answer plus the agent's self-assessment."""

    unblock: str = Field(
        description=(
            "The direct, correct answer to what they're stuck on right now, with a "
            "minimal runnable example. Empty string if needs_clarification is set or "
            "the request was declined."
        )
    )
    understand: str = Field(
        description="The concept underneath — the *why*. Empty string if not applicable."
    )
    grow: str = Field(
        description=(
            "Common pitfalls, the idiomatic version, and one suggested next step. "
            "Flag any outdated APIs from the sources here. Empty string if not applicable."
        )
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description=(
            "high = well supported by strong, on-topic sources; medium = partial or "
            "dated support; low = little/no corpus support or answered from general "
            "knowledge."
        )
    )
    grounded: bool = Field(
        description=(
            "True if the answer is based on the retrieved Stack Overflow context. "
            "False if answered from general knowledge (label it as such), or if this "
            "is a clarification/decline."
        )
    )
    needs_clarification: str | None = Field(
        default=None,
        description=(
            "If the question is too ambiguous to answer well, the single clarifying "
            "question to ask back. Otherwise null."
        ),
    )
