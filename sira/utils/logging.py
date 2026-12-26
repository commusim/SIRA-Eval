"""Logging and progress helpers."""
from __future__ import annotations

import logging
import sys

from tqdm import tqdm


def get_logger(name: str = "sira", level: int = logging.INFO) -> logging.Logger:
    """Return a stderr logger with a simple, stable format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def progress(iterable=None, total: int | None = None, desc: str = "progress"):
    """Return a tqdm progress wrapper."""
    return tqdm(iterable, total=total, desc=desc, dynamic_ncols=True, mininterval=0.5)
