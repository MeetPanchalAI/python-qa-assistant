"""Logging setup used by the API, the agent, and the CLI scripts.

A single, dependency-free colored formatter gives readable, aligned output:

    12:00:01  INFO   app.agent.graph    tutor agent loaded (model=claude-opus-4-8)

Colors are used only on a real terminal (and can be forced/disabled via env), so
piped or file output stays clean. Noisy third-party loggers are turned down so the
agent's own trace stays front and centre.
"""

import logging
import os
import sys

from app.config import get_settings

_CONFIGURED = False

# ANSI styles (kept tiny and local — no colour library needed).
_RESET = "\033[0m"
_DIM = "\033[2m"
_LEVEL_COLOR = {
    "DEBUG": "\033[36m",     # cyan
    "INFO": "\033[32m",      # green
    "WARNING": "\033[33m",   # yellow
    "ERROR": "\033[31m",     # red
    "CRITICAL": "\033[1;37;41m",  # white on red
}

# Libraries that would otherwise drown out our logs.
_NOISY = ("httpx", "httpcore", "urllib3", "asyncio", "chromadb", "sentence_transformers")


def _use_color(stream) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


class ColorFormatter(logging.Formatter):
    """Compact `time  LEVEL  name  message` with the level coloured."""

    def __init__(self, use_color: bool) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, self.datefmt)
        level = f"{record.levelname:<7}"
        name = f"{record.name:<18}"
        msg = record.getMessage()
        if record.exc_info:
            msg = f"{msg}\n{self.formatException(record.exc_info)}"

        if self.use_color:
            color = _LEVEL_COLOR.get(record.levelname, "")
            ts = f"{_DIM}{ts}{_RESET}"
            level = f"{color}{level}{_RESET}"
            name = f"{_DIM}{name}{_RESET}"
        return f"{ts}  {level}  {name}  {msg}"


def configure_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    settings = get_settings()
    stream = sys.stderr
    # Emit UTF-8 so the trace glyphs (▶ ■ 🧠 🔎) render on Windows consoles too.
    try:
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, ValueError):
        pass  # stream replaced (e.g. pytest capture) — leave it as-is
    handler = logging.StreamHandler(stream)
    handler.setFormatter(ColorFormatter(_use_color(stream)))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(settings.log_level.upper())

    for noisy in _NOISY:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
