import io
import sys

from vidsearch import cli

HIT = {"score": 0.9, "video": "/v/a.mp4", "t": 3.0, "time": "0:03", "source": "visual"}


class _Tty(io.StringIO):
    def isatty(self):
        return True


def _print(monkeypatch, res, as_json=False, links=True, tty=True):
    out = _Tty() if tty else io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    cli._print_results(res, as_json, links=links)
    return out.getvalue()


def test_links_printed_on_tty(monkeypatch):
    text = _print(monkeypatch, [HIT])
    assert "\x1b]8;;file://" in text
    assert "a.mp4\x1b]8;;\x1b\\" in text


def test_no_links_flag_disables_links(monkeypatch):
    text = _print(monkeypatch, [HIT], links=False)
    assert "\x1b]8" not in text
    assert "a.mp4" in text


def test_no_links_when_not_a_tty(monkeypatch):
    text = _print(monkeypatch, [HIT], tty=False)
    assert "\x1b]8" not in text
    assert "a.mp4" in text


def test_json_output_has_no_links(monkeypatch):
    text = _print(monkeypatch, [HIT], as_json=True)
    assert "\x1b]8" not in text


def test_link_uri_quotes_spaces(monkeypatch):
    hit = dict(HIT, video="/v/my clip.mp4")
    text = _print(monkeypatch, [hit])
    assert "my%20clip.mp4" in text
    assert "my clip.mp4" in text


def test_cli_no_links_flag(monkeypatch):
    class _FakeIndex:
        def search(self, query, k, **kwargs):
            return [HIT]

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    out = _Tty()
    monkeypatch.setattr(sys, "stdout", out)
    cli.main(["search", "anything", "--no-links"])
    assert "\x1b]8" not in out.getvalue()


def test_cli_links_by_default_on_tty(monkeypatch):
    class _FakeIndex:
        def search(self, query, k, **kwargs):
            return [HIT]

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    out = _Tty()
    monkeypatch.setattr(sys, "stdout", out)
    cli.main(["search", "anything"])
    assert "\x1b]8;;file://" in out.getvalue()
