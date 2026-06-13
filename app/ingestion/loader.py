"""Load the raw Kaggle Stack Overflow Python CSVs.

Dataset: https://www.kaggle.com/datasets/stackoverflow/pythonquestions
  - Questions.csv: Id, OwnerUserId, CreationDate, Score, Title, Body
  - Answers.csv:   Id, OwnerUserId, CreationDate, ParentId, Score, Body

The files are latin-1 encoded in the published dataset.
"""

import pandas as pd

from app.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_ENCODING = "latin-1"


def load_questions() -> pd.DataFrame:
    settings = get_settings()
    logger.info("loading questions from %s", settings.questions_csv)
    cols = ["Id", "Score", "Title", "Body"]
    df = pd.read_csv(settings.questions_csv, encoding=_ENCODING, usecols=cols)
    df = df.dropna(subset=["Title", "Body"])
    if settings.max_questions > 0:
        df = df.sort_values("Score", ascending=False).head(settings.max_questions)
    logger.info("loaded %d questions", len(df))
    return df


def load_answers() -> pd.DataFrame:
    settings = get_settings()
    logger.info("loading answers from %s", settings.answers_csv)
    cols = ["Id", "ParentId", "Score", "Body"]
    df = pd.read_csv(settings.answers_csv, encoding=_ENCODING, usecols=cols)
    df = df.dropna(subset=["Body"])
    df = df[df["Score"] >= settings.min_answer_score]
    logger.info("loaded %d answers (score >= %d)", len(df), settings.min_answer_score)
    return df
