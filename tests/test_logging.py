"""Logging: core logs instead of printing, and --quiet / --verbose decide what the command line shows."""
import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from vidsearch import cli, core, logsetup
from vidsearch.core import VidSearch

HIT = {"score": 0.9, "video": "/v/a.mp4", "t": 3.0, "time": "0:03", "source": "visual"}


def _video_search(frames=3):
    """A VidSearch with just enough fake parts to run add_video."""
    vs = VidSearch.__new__(VidSearch)
    vs.extractor = types.SimpleNamespace(frames=lambda path: iter([(float(t), object()) for t in range(frames)]))
    vs.encoder = types.SimpleNamespace(encode_images=lambda images: np.zeros((len(images), 2), dtype="float32"))
    vs.index = types.SimpleNamespace(add=lambda vectors, metas: None)
    vs.batch_size = 2
    vs.ocr = None
    vs.transcriber = None
    vs.videos = {}
    return vs


class _FakeSearch:
    def search(self, query, k, **kwargs):
        return [HIT]


def _fake_load(monkeypatch):
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path, **kwargs: _FakeSearch()))


def _fake_index_run(monkeypatch):
    class FakeVidSearch:
        def __init__(self, **kwargs):
            pass

        def add_path(self, path, **kwargs):
            return 0

        def save(self, path, **kwargs):
            pass

    monkeypatch.setattr(cli, "VidSearch", FakeVidSearch)


# ---- the logger setup ----


def test_default_shows_progress_on_stderr(capsys):
    logsetup.configure_cli_logging()
    logging.getLogger("vidsearch.core").info("indexed 3 frames from a.mp4")
    captured = capsys.readouterr()
    assert captured.err == "indexed 3 frames from a.mp4\n"
    assert captured.out == ""


def test_quiet_keeps_only_warnings(capsys):
    logsetup.configure_cli_logging(quiet=True)
    log = logging.getLogger("vidsearch.core")
    log.info("progress")
    log.warning("skipped a.mp4: boom")
    assert capsys.readouterr().err == "skipped a.mp4: boom\n"


def test_verbose_adds_debug_details(capsys):
    logsetup.configure_cli_logging(verbose=True)
    logging.getLogger("vidsearch.core").debug("decoding frames from a.mp4")
    assert capsys.readouterr().err == "debug: decoding frames from a.mp4\n"


def test_configuring_twice_does_not_repeat_the_output(capsys):
    logsetup.configure_cli_logging()
    logsetup.configure_cli_logging()
    logging.getLogger("vidsearch").info("once")
    assert capsys.readouterr().err == "once\n"


def test_reset_restores_the_library_defaults():
    logsetup.configure_cli_logging(quiet=True)
    logsetup.reset_logging()
    logger = logging.getLogger("vidsearch")
    assert logger.level == logging.NOTSET
    assert logger.propagate is True
    assert all(h.get_name() != logsetup._HANDLER_NAME for h in logger.handlers)  # pytest adds its own


def test_progress_bar_setting_follows_the_level():
    logsetup.reset_logging()
    assert logsetup.progress_enabled() is True
    logsetup.configure_cli_logging(quiet=True)
    assert logsetup.progress_enabled() is False
    logsetup.configure_cli_logging(verbose=True)
    assert logsetup.progress_enabled() is True


# ---- core logs instead of printing ----


def test_add_video_logs_progress_at_info(caplog):
    logsetup.reset_logging()  # a library user who has not set anything up
    with caplog.at_level(logging.INFO, logger="vidsearch"):
        _video_search().add_video("clip.mp4")
    assert {(r.name, r.levelno) for r in caplog.records} == {("vidsearch.core", logging.INFO)}
    expected = os.path.abspath("clip.mp4")
    assert f"indexed 3 frames from {expected}" in caplog.text


def test_add_video_prints_nothing(capsys):
    logsetup.reset_logging()
    _video_search().add_video("clip.mp4")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_verbose_false_silences_the_info_messages(caplog):
    logsetup.reset_logging()
    with caplog.at_level(logging.DEBUG, logger="vidsearch"):
        _video_search().add_video("clip.mp4", verbose=False)
    assert {r.levelno for r in caplog.records} == {logging.DEBUG}


def test_quiet_hides_the_progress_bar(monkeypatch):
    bars = []
    monkeypatch.setattr(core, "tqdm", lambda frames, **kwargs: bars.append(kwargs) or frames)
    logsetup.configure_cli_logging(quiet=True)
    _video_search().add_video("clip.mp4")
    assert bars == []
    logsetup.configure_cli_logging()
    _video_search().add_video("clip.mp4")
    assert len(bars) == 1


def test_core_does_not_print():
    assert "print(" not in Path(core.__file__).read_text(encoding="utf-8")


# ---- the command line ----


@pytest.mark.parametrize(
    ("flags", "shown"),
    [([], True), (["--verbose"], True), (["-v"], True), (["--quiet"], False), (["-q"], False)],
)
def test_index_status_line_follows_the_flags(monkeypatch, capsys, flags, shown):
    _fake_index_run(monkeypatch)
    cli.main(["index", "videos/", "-o", "idx", *flags])
    assert ("saved index to idx" in capsys.readouterr().err) is shown


def test_quiet_and_verbose_cannot_be_combined(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["search", "anything", "--quiet", "--verbose"])
    assert info.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_quiet_does_not_hide_search_results(monkeypatch, capsys):
    _fake_load(monkeypatch)
    cli.main(["search", "anything", "--quiet"])
    assert "a.mp4" in capsys.readouterr().out


def test_csv_status_line_follows_quiet(monkeypatch, capsys, tmp_path):
    _fake_load(monkeypatch)
    cli.main(["search", "anything", "--csv", str(tmp_path / "r.csv")])
    assert "saved" in capsys.readouterr().err
    cli.main(["search", "anything", "--csv", str(tmp_path / "r.csv"), "--quiet"])
    assert "saved" not in capsys.readouterr().err


# ---- a well-behaved library ----


def test_library_installs_a_null_handler():
    handlers = logging.getLogger("vidsearch").handlers
    assert any(isinstance(h, logging.NullHandler) for h in handlers)
    logsetup.reset_logging()  # undoing the command line setup keeps it
    assert any(isinstance(h, logging.NullHandler) for h in logging.getLogger("vidsearch").handlers)


def test_importing_vidsearch_does_not_make_a_host_program_print_warnings():
    code = "import logging, vidsearch; logging.getLogger('vidsearch.core').warning('should stay silent')"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent
    )
    assert result.returncode == 0
    assert "should stay silent" not in result.stderr
