# Python Q&A Tutor 🐍

An **agentic Python tutor** that answers questions grounded in the
[Stack Overflow Python Q&A dataset](https://www.kaggle.com/datasets/stackoverflow/pythonquestions),
built with **FastAPI + LangGraph + Claude**.

A single LangGraph agent with one tool (`search_corpus`) decides when to search the
corpus, judges whether the hits are good enough, and then teaches the answer as
**Unblock → Understand → Grow** — with confidence, a grounded flag, and real citations.
It's a multi-turn chat (history kept per conversation) served behind a simple web UI.

**Live demo:** https://meetp4444-python-qa-tutor.hf.space

## Run it locally

```bash
# 1. Install
python -m venv .venv && .venv\Scripts\activate     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure — copy the example and add your Anthropic API key
cp .env.example .env

# 3. Get the data — download Questions.csv and Answers.csv into data/raw/
#    https://www.kaggle.com/datasets/stackoverflow/pythonquestions

# 4. Build the vector index (offline, one-time)
python -m scripts.ingest

# 5. Run
uvicorn app.main:app --reload
```

Open **http://localhost:8000** for the chat UI (API docs at `/docs`).
