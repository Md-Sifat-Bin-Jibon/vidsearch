import io
import sys

from vidsearch import cli

HIT = {"score": 0.9, "video": "/v/a.mp4", "t": 3.0, "time": "0:03", "source": "visual"}


class _Tty(io.StringIO):
    def isatty(self):
        return True


class _FakeIndex:
    def search(self, query, k, **kwargs):
        return [HIT]


def _print(monkeypatch, res, **kwargs):
    out = _Tty()
    monkeypatch.setattr(sys, "stdout", out)
    cli._print_results(res, False, **kwargs)
    return out.getvalue()


def _search(monkeypatch, *args):
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    out = _Tty()
    monkeypatch.setattr(sys, "stdout", out)
    cli.main(["search", "anything", *args])
    return out.getvalue()


def test_bars_and_emoji_by_default(monkeypatch):
    text = _print(monkeypatch, [HIT])
    assert "█" in text
    assert "👁" in text


def test_plain_bars_and_no_emoji_without_color(monkeypatch):
    text = _print(monkeypatch, [HIT], color=False)
    assert "#" in text
    assert "█" not in text
    assert "👁" not in text
    assert "a.mp4" in text


def test_links_stay_on_without_color(monkeypatch):
    text = _print(monkeypatch, [HIT], color=False)
    assert "\x1b]8;;file://" in text


def test_cli_no_color_flag(monkeypatch):
    text = _search(monkeypatch, "--no-color")
    assert "#" in text
    assert "█" not in text
    assert "👁" not in text


def test_cli_honours_no_color_env(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    text = _search(monkeypatch)
    assert "#" in text
    assert "█" not in text


def test_cli_empty_no_color_keeps_color(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "")
    text = _search(monkeypatch)
    assert "█" in text
