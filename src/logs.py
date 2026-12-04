"""Logging setup for entry points: the src modules' messages on stdout, as plain text."""

import logging
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent


def configure_logging() -> None:
    """Print the src modules' INFO and higher messages to stdout, message text only.

    Only the loggers of the src modules get the handler, so third-party loggers keep their
    own setup (hydromt's catalog logger prints through its own handler). Without this call
    the src warnings still show, on stderr, through Python's last-resort handler; INFO does
    not. Does nothing when the root logger already has a handler (an entry point or test
    runner that configured logging itself) or when called a second time.
    """
    if logging.getLogger().handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    for module in sorted(p.stem for p in _SRC_DIR.glob("*.py")):
        logger = logging.getLogger(module)
        if not logger.handlers:
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
