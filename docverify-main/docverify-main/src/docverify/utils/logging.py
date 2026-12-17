"""Structured logging for CLI scripts and training loops."""

from __future__ import annotations

import logging
import sys
from typing import Optional


_CONFIGURED = False


def get_logger(name: str = "docverify", level: Optional[str] = None) -> logging.Logger:
    """Return a module logger. Configures root handler once."""
    global _CONFIGURED
    logger = logging.getLogger(name)

    if not _CONFIGURED:
        lvl = (level or "INFO").upper()
        root = logging.getLogger("docverify")
        root.setLevel(lvl)
        if not root.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(
                logging.Formatter(
                    fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            root.addHandler(handler)
        _CONFIGURED = True

    if level is not None:
        logger.setLevel(level.upper())
    return logger
