"""Shell tab-completion: optional argcomplete hook and the value completers on `vidsearch index`."""
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from vidsearch import cli

ROOT = Path(__file__).resolve().parent.parent


def _parser_from_main(monkeypatch):
    """Run cli.main with a fake argcomplete that captures the parser and stops before parsing."""
    captured = []

    def autocomplete(parser):
        captured.append(parser)
        raise SystemExit(0)

    monkeypatch.setitem(sys.modules, "argcomplete", types.SimpleNamespace(autocomplete=autocomplete))
    with pytest.raises(SystemExit):
        cli.main(["info"])
    return captured[0]


def _option(parser, command, flag):
    sub = next(a for a in parser._actions if a.dest == "cmd").choices[command]
    return next(a for a in sub._actions if flag in a.option_strings)


def test_missing_argcomplete_is_ignored(monkeypatch):
    monkeypatch.setitem(sys.modules, "argcomplete", None)  # makes `import argcomplete` raise ImportError
    assert cli._enable_completion(cli.argparse.ArgumentParser()) is None


def test_index_options_offer_registered_names(monkeypatch):
    parser = _parser_from_main(monkeypatch)
    assert {"numpy", "faiss", "chroma"} <= set(_option(parser, "index", "--index").completer())
    assert {"fixed_fps", "pyav", "keyframes"} <= set(_option(parser, "index", "--extractor").completer())
    assert "siglip" in _option(parser, "index", "--encoder").completer()
    assert _option(parser, "index", "--device").completer() == ["cpu", "cuda", "mps"]
    assert "large-v3" in _option(parser, "index", "--whisper-model").completer()


def _complete(line, tmp_path):
    """Ask the real CLI for completions of `line`, the way a shell does through argcomplete."""
    pytest.importorskip("argcomplete")
    out = tmp_path / "completions.txt"
    env = dict(
        os.environ,
        _ARGCOMPLETE="1",
        _ARGCOMPLETE_IFS="\n",
        _ARGCOMPLETE_STDOUT_FILENAME=str(out),
        COMP_LINE=line,
        COMP_POINT=str(len(line)),
        PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])),
    )
    subprocess.run([sys.executable, "-m", "vidsearch"], env=env, check=True, timeout=120)
    return set(out.read_text().split())


def test_completes_subcommands(tmp_path):
    assert _complete("vidsearch in", tmp_path) == {"index", "info"}


def test_completes_index_backend_values(tmp_path):
    assert {"numpy", "faiss", "chroma"} <= _complete("vidsearch index videos --index ", tmp_path)


def test_completes_search_mode_choices(tmp_path):
    assert _complete("vidsearch search --mode h", tmp_path) == {"hybrid"}


def test_completes_video_names_from_the_index(tmp_path):
    db = tmp_path / "db"
    db.mkdir()
    (db / "config.json").write_text('{"videos": {"/v/lec1.mp4": {}, "/v/lec2.mp4": {}, "/v/intro.mp4": {}}}')
    # as_posix: the shell-style split of COMP_LINE would read Windows backslashes as escapes
    line = f"vidsearch search cats --db {db.as_posix()} --video l"
    assert _complete(line, tmp_path) == {"lec1.mp4", "lec2.mp4"}
