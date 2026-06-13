"""CLI entry point to build the vector index.

Usage:
    python -m scripts.ingest
"""

from app.core.logging import get_logger
from app.ingestion.build_index import build_index

logger = get_logger("ingest")


def main() -> None:
    count = build_index()
    logger.info("Done. %d chunks indexed.", count)


if __name__ == "__main__":
    main()
