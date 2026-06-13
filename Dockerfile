FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Install deps first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

# Bake the prebuilt vector index into the image. Build the index first with
# `python -m scripts.ingest` (it must exist in the build context). For hosts with
# a persistent disk you can instead mount it at /app/data/chroma and drop this line.
COPY data/chroma ./data/chroma

EXPOSE 8000

# $PORT is honoured by most PaaS (Render/Railway/HF Spaces); defaults to 8000.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
