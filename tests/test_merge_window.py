"""Tests for the configurable merge window: `--window` and `search(window=...)` (issue #43)."""
import numpy as np
import pytest

from vidsearch import cli
from vidsearch.core import VidSearch, merge_hits
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.array([1.0, 0.9, 0.8, 0.7], dtype="float32") for _ in texts]


def _vs():
    """VidSearch with a stub encoder and four frames of one video at 0s, 2s, 8s and 20s, best score first."""
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.index = NumpyIndex()
    vs.index.add(np.eye(4, dtype="float32"), [{"video": "/v/a.mp4", "t": t} for t in (0.0, 2.0, 8.0, 20.0)])
    vs.transcript = TranscriptIndex()
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    return vs


def _times(res):
    return [r["t"] for r in res]


def test_merge_hits_window():
    hits = [(0.9, {"video": "a", "t": 0}), (0.8, {"video": "a", "t": 2}), (0.7, {"video": "a", "t": 8})]
    assert [m["t"] for _, m in merge_hits(hits, 0)] == [0, 2, 8]
    assert [m["t"] for _, m in merge_hits(hits, 10)] == [0]


def test_search_default_window_is_three_seconds():
    assert _times(_vs().search("q", mode="visual")) == [0.0, 8.0, 20.0]


def test_search_window_zero_keeps_every_hit():
    assert _times(_vs().search("q", mode="visual", window=0)) == [0.0, 2.0, 8.0, 20.0]


def test_search_wider_window_merges_more():
    assert _times(_vs().search("q", mode="visual", window=10)) == [0.0, 20.0]


def test_search_rejects_negative_window():
    with pytest.raises(ValueError, match="window"):
        _vs().search("q", mode="visual", window=-1)


def test_cli_passes_window_to_search(monkeypatch, capsys):
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _vs()))
    cli.main(["search", "q", "--mode", "visual", "--window", "10", "--json"])
    out = capsys.readouterr().out
    assert '"t": 0.0' in out and '"t": 20.0' in out and '"t": 8.0' not in out


@pytest.mark.parametrize("value", ["-1", "abc", "nan", "inf"])
def test_cli_rejects_bad_window(value, capsys):
    with pytest.raises(SystemExit):
        cli.main(["search", "q", "--window", value])
    assert "expected a number of seconds" in capsys.readouterr().err
