import json
import subprocess
import sys

import pytest

from vidsearch import cli

HIT = {"score": 0.9, "video": "/v/a.mp4", "t": 3.0, "time": "0:03", "source": "visual"}


class _FakeIndex:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k, **kwargs):
        return list(self.hits)

    def search_image(self, image, k, **kwargs):
        return list(self.hits)


def _load(monkeypatch, hits):
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex(hits)))


def test_hits_exit_0(monkeypatch, capsys):
    _load(monkeypatch, [HIT])
    assert cli.run(["search", "dog"]) == cli.EXIT_OK == 0
    assert "a.mp4" in capsys.readouterr().out


def test_no_matches_exit_1(monkeypatch, capsys):
    _load(monkeypatch, [])
    assert cli.run(["search", "dog"]) == cli.EXIT_NO_MATCHES == 1
    assert "No matches found." in capsys.readouterr().out


def test_no_matches_json_still_prints_empty_list(monkeypatch, capsys):
    _load(monkeypatch, [])
    assert cli.run(["search", "dog", "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == []


def test_image_search_exit_codes(monkeypatch, tmp_path):
    img = tmp_path / "q.jpg"
    img.write_bytes(b"x")
    _load(monkeypatch, [HIT])
    assert cli.run(["search", "--image", str(img)]) == 0
    _load(monkeypatch, [])
    assert cli.run(["search", "--image", str(img)]) == 1


def test_interactive_prompt_exits_0(monkeypatch):
    _load(monkeypatch, [])
    answers = iter(["dog", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert cli.run(["search"]) == 0


def test_error_message_exits_2(tmp_path, capsys):
    assert cli.run(["search", "dog", "--db", str(tmp_path / "missing")]) == cli.EXIT_ERROR == 2
    assert "No index found" in capsys.readouterr().err


def test_bad_flag_value_exits_2(monkeypatch, capsys):
    _load(monkeypatch, [HIT])
    assert cli.run(["search", "dog", "--top-per-video", "0"]) == 2
    assert "--top-per-video must be at least 1" in capsys.readouterr().err


def test_usage_error_exits_2():
    with pytest.raises(SystemExit) as e:
        cli.run(["search", "dog", "--no-such-flag"])
    assert e.value.code == 2


def test_runtime_error_exits_2(monkeypatch, capsys):
    def boom(cls, path):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(boom))
    assert cli.run(["search", "dog"]) == 2
    assert "disk on fire" in capsys.readouterr().err


def test_main_still_raises_for_python_callers(tmp_path):
    with pytest.raises(SystemExit, match="No index found"):
        cli.main(["search", "dog", "--db", str(tmp_path / "missing")])


def test_python_dash_m_uses_exit_codes(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "vidsearch", "search", "dog", "--db", str(tmp_path / "missing")],
        capture_output=True, text=True,
    )
    assert proc.returncode == 2
    assert "No index found" in proc.stderr
