.PHONY: install dev ingest run test lint docker-build docker-run smoke

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

ingest:
	python -m scripts.ingest

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

test:
	pytest

lint:
	ruff check app tests scripts

smoke:
	python -m scripts.smoke_test

docker-build:
	docker build -t python-qa-assistant .

docker-run:
	docker run --rm -p 8000:8000 --env-file .env \
		-v $$(pwd)/data/chroma:/app/data/chroma python-qa-assistant
