"""Centralized logging configuration for EchoSight."""

import logging
import sys


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root EchoSight logger with consistent formatting."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger("echosight")
    root_logger.setLevel(numeric_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(numeric_level)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            handler.setLevel(numeric_level)

    root_logger.propagate = False
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the echosight namespace."""
    if name.startswith("echosight"):
        return logging.getLogger(name)
    return logging.getLogger(f"echosight.{name}")
