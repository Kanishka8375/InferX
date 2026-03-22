"""Rich-based logging setup for InferX."""

from __future__ import annotations

import logging
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme

INFERX_THEME = Theme(
    {
        "info": "cyan",
        "warning": "yellow",
        "error": "bold red",
        "success": "bold green",
        "stage": "bold blue",
        "metric": "bold magenta",
        "dim": "dim",
    }
)

console = Console(theme=INFERX_THEME)


def setup_logger(
    name: str = "inferx",
    level: int = logging.INFO,
    verbose: bool = False,
    quiet: bool = False,
) -> logging.Logger:
    """Configure and return the InferX logger."""
    if verbose:
        level = logging.DEBUG
    elif quiet:
        level = logging.WARNING

    handler = RichHandler(
        console=console,
        show_time=True,
        show_path=verbose,
        rich_tracebacks=True,
        markup=True,
    )
    handler.setLevel(level)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.propagate = False

    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Get a child logger under the inferx namespace."""
    base = "inferx"
    if name:
        return logging.getLogger(f"{base}.{name}")
    return logging.getLogger(base)


# Initialize default logger
_logger = setup_logger()
