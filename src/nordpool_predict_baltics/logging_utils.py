"""Logging configuration using Rich."""

import logging

from rich.console import Console
from rich.logging import RichHandler


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logger with Rich formatting and return package logger."""
    console = Console(stderr=True)
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
        force=True,
    )
    return logging.getLogger("nordpool_predict_baltics")
