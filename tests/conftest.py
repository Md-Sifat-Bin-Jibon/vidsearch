"""Test setup shared by every test module."""
import pytest

from vidsearch import logsetup


@pytest.fixture(autouse=True)
def _console_logging():
    """Show vidsearch's log messages on stderr, as the command line does, and undo it after each test.

    Tests that read the console (capsys) then see warnings such as "skipped broken.mp4: ..." as before.
    Tests of the library's own logging call ``logsetup.reset_logging()`` first and use ``caplog``.
    """
    logsetup.configure_cli_logging()
    yield
    logsetup.reset_logging()
