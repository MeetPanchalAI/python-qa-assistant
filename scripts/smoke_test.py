"""Fire a batch of diverse questions at a running API and print the results.

Usage:
    python -m scripts.smoke_test                 # hits http://localhost:8000
    BASE_URL=https://my-app.onrender.com python -m scripts.smoke_test

This produces the evidence for tests/test_queries.md (questions + responses).
Requires the server to be running with a built index.
"""

import json
import os

import httpx

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000")

QUESTIONS = [
    "How do I read a JSON file in Python?",
    "How do I reverse a list?",
    "How do I drop NaN rows in a pandas DataFrame?",
    'Why do I get "IndentationError: unexpected indent"?',
    "What is a list comprehension and when should I use one?",
    "How do I install a package with pip inside a virtualenv?",
    "What is the difference between threading and multiprocessing?",
    "What is the capital of France?",  # out-of-scope; should decline
]


def main() -> None:
    with httpx.Client(base_url=BASE_URL, timeout=60) as client:
        health = client.get("/health").json()
        print(f"health: {json.dumps(health)}\n")
        for i, q in enumerate(QUESTIONS, 1):
            resp = client.post("/ask", json={"question": q})
            if resp.status_code != 200:
                print(f"[{i}] {q}\n  -> HTTP {resp.status_code}: {resp.text}\n")
                continue
            body = resp.json()
            srcs = ", ".join(s["url"] for s in body["sources"][:3])
            summary = body.get("needs_clarification") or body["answer"]["unblock"]
            print(f"[{i}] {q}")
            print(f"  confidence={body['confidence']} grounded={body['grounded']}")
            print(f"  answer: {summary[:300]}")
            print(f"  sources: {srcs}\n")


if __name__ == "__main__":
    main()
