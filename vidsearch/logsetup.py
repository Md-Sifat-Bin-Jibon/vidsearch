"""Logging for VidSearch.

Library code logs to the ``vidsearch`` logger (``log = logging.getLogger(__name__)`` in each module) and does not
print. Like any library, vidsearch installs only a ``NullHandler``: nothing is shown until the host program
enables logging (for example ``logging.basicConfig(level=logging.INFO)``). The command line turns the messages
into console output with ``configure_cli_logging``.
"""
import logging
import sys

LOGGER_NAME = "vidsearch"
_HANDLER_NAME = "vidsearch-cli"

# A library must not configure logging for the program that imports it: without a handler of its own, Python's
# last-resort handler would print our warnings on the host's stderr.
logging.getLogger(LOGGER_NAME).addHandler(logging.NullHandler())


class _Stderr(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is when a message is emitted, so redirection and test capture work."""

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, value):  # StreamHandler assigns its stream in __init__; ours is always looked up live
        pass


class _Format(logging.Formatter):
    def format(self, record):
        text = super().format(record)
        return f"debug: {text}" if record.levelno == logging.DEBUG else text


def configure_cli_logging(quiet: bool = False, verbose: bool = False) -> None:
    """Print vidsearch's log messages to stderr (``quiet``: warnings and up only; ``verbose``: debug too)."""
    reset_logging()
    logger = logging.getLogger(LOGGER_NAME)
    handler = _Stderr()
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(_Format("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING if quiet else logging.DEBUG if verbose else logging.INFO)


def reset_logging() -> None:
    """Undo ``configure_cli_logging`` (used between tests and by programs that call the CLI in-process)."""
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        if handler.get_name() == _HANDLER_NAME:
            logger.removeHandler(handler)
    logger.setLevel(logging.NOTSET)
    logger.propagate = True


def progress_enabled() -> bool:
    """False only when the command line asked for ``--quiet``; unconfigured library use keeps the progress bar."""
    return logging.getLogger(LOGGER_NAME).level <= logging.INFO
