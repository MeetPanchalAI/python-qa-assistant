"""Unit tests for the RAG building blocks that need no network/model."""

from langchain_core.documents import Document

from app.ingestion.preprocess import html_to_text
from app.rag.prompts import build_user_prompt, format_context


def test_html_to_text_strips_markup():
    assert "print" in html_to_text("<p>Use <code>print()</code></p>")
    assert "<" not in html_to_text("<div><b>bold</b></div>")


def test_format_context_numbers_sources():
    docs = [
        Document(page_content="answer A", metadata={"title": "T1", "score": 5}),
        Document(page_content="answer B", metadata={"title": "T2", "score": 3}),
    ]
    ctx = format_context(docs)
    assert "[1]" in ctx and "[2]" in ctx
    assert "T1" in ctx and "T2" in ctx


def test_format_context_handles_empty():
    assert "no relevant" in format_context([]).lower()


def test_build_user_prompt_includes_question():
    prompt = build_user_prompt("How to reverse a list?", [])
    assert "How to reverse a list?" in prompt
    assert "Context:" in prompt
