"""Turn raw Q&A rows into clean, chunked LangChain Documents.

Strategy: for each question, attach its single highest-scored answer, strip the
HTML to plain text, and build one document per Q&A pair. Pairing the question
with its accepted-style answer keeps each chunk self-contained and retrievable.
"""

import pandas as pd
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.logging import get_logger

logger = get_logger(__name__)

_SO_URL = "https://stackoverflow.com/questions/{qid}"


def html_to_text(html: str) -> str:
    return BeautifulSoup(str(html), "lxml").get_text(separator="\n").strip()


def build_documents(questions: pd.DataFrame, answers: pd.DataFrame) -> list[Document]:
    """Join each question to its top-scored answer and emit Q&A documents."""
    top_answers = (
        answers.sort_values("Score", ascending=False)
        .groupby("ParentId", as_index=False)
        .first()
    )
    merged = questions.merge(
        top_answers, left_on="Id", right_on="ParentId", suffixes=("_q", "_a")
    )
    logger.info("paired %d questions with a top answer", len(merged))

    docs: list[Document] = []
    for row in merged.itertuples(index=False):
        qid = int(row.Id_q)
        title = str(row.Title)
        question_text = html_to_text(row.Body_q)
        answer_text = html_to_text(row.Body_a)
        content = (
            f"Question: {title}\n\n{question_text}\n\n"
            f"Top answer:\n{answer_text}"
        )
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "question_id": qid,
                    "title": title,
                    "score": int(row.Score_q),
                    "answer_score": int(row.Score_a),
                    "url": _SO_URL.format(qid=qid),
                },
            )
        )
    return docs


def chunk_documents(
    docs: list[Document], chunk_size: int = 1200, chunk_overlap: int = 150
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("split %d documents into %d chunks", len(docs), len(chunks))
    return chunks
