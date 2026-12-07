"""CLI output must not crash when stdout is not UTF-8 (e.g. redirected to a file on Windows)."""
import io
import sys

from vidsearch import cli


class _FakeIndex:
    def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
               sort="score", scoring="keyword"):
        return [
            {"score": 0.9, "video": "/v/a.mp4", "t": 3.0, "time": "0:03", "source": "visual"},
            {"score": 0.5, "video": "/v/b.mp4", "t": 7.0, "time": "0:07", "source": "speech", "text": "নয় বিলিয়ন"},
        ]


def _cp1252_stream():
    raw = io.BytesIO()
    return raw, io.TextIOWrapper(raw, encoding="cp1252")


def test_search_prints_on_cp1252_stdout(monkeypatch):
    raw_out, out = _cp1252_stream()
    _, err = _cp1252_stream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))

    cli.main(["search", "nine billion"])
    sys.stdout.flush()

    text = raw_out.getvalue().decode("utf-8")
    assert "█" in text and "👁" in text and "🗣" in text
    assert "নয় বিলিয়ন" in text
