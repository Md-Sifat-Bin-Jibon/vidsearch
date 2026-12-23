"""Tests for the configurable merge window (issue #43)."""
import numpy as np
import pytest

from vidsearch import cli
from vidsearch.core import VidSearch, merge_hits
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.ones(3, dtype="float32") for _ in texts]

    def encode_images(self, imgs):
        return [np.ones(3, dtype="float32") for _ in imgs]


def _vs() -> VidSearch:
    """Same video with frames 4s apart: the default 3s window keeps them, a bigger window merges them."""
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.index = NumpyIndex()
    vs.index.add(
        np.eye(3, dtype="float32"),
        [
            {"video": "/v/a.mp4", "t": 0.0},
            {"video": "/v/a.mp4", "t": 4.0},
            {"video": "/v/a.mp4", "t": 8.0},
        ],
    )
    vs.transcript = TranscriptIndex()
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    return vs


def test_default_window_keeps_hits_4s_apart():
    res = _vs().search("anything", k=10, mode="visual")
    assert [r["t"] for r in res] == [0.0, 4.0, 8.0]


def test_small_window_keeps_nearby_hits_separate():
    res = _vs().search("anything", k=10, mode="visual", window=0.5)
    assert [r["t"] for r in res] == [0.0, 4.0, 8.0]


def test_large_window_collapses_all_hits():
    res = _vs().search("anything", k=10, mode="visual", window=20.0)
    assert len(res) == 1
    assert res[0]["t"] == 0.0  # best score is kept; all scores tie, first in order wins


def test_window_zero_disables_merging():
    res = _vs().search("anything", k=10, mode="visual", window=0.0)
    assert len(res) == 3


@pytest.mark.parametrize("window", [0.0, 0.5, 3.0])
def test_merge_keeps_first_tie_at_the_boundary_and_preserves_other_videos(window):
    first = (0.9, {"video": "a", "t": 1.0})
    boundary = (0.9, {"video": "a", "t": 1.0 + window})
    other = (0.9, {"video": "b", "t": 1.0})
    outside = (0.8, {"video": "a", "t": 1.5 + window})
    assert merge_hits([first, boundary, other, outside], window=window) == [first, other, outside]


def test_cli_passes_window_to_search(monkeypatch):
    received = {}

    class _FakeIndex:
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
               sort="score", speakers=None):
            received["window"] = window
            return [{"score": 0.9, "video": "/v/a.mp4", "t": 0.0, "time": "0:00", "source": "visual"}]

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    cli.main(["search", "query", "--window", "7.5"])
    assert received["window"] == 7.5


def test_merge_hits_rejects_negative_window():
    with pytest.raises(ValueError):
        merge_hits([(0.9, {"video": "/v/a.mp4", "t": 1.0})], window=-1)


def test_cli_rejects_negative_window():
    with pytest.raises(SystemExit) as e:
        cli.main(["search", "query", "--window", "-2"])
    assert "--window" in str(e.value)


def test_cli_allows_zero_window():
    """--window 0 disables merging (except exact duplicates); must pass validation."""
    class _FakeIndex:
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
               sort="score", speakers=None):
            return [{"score": 0.9, "video": "/v/a.mp4", "t": 0.0, "time": "0:00", "source": "visual"}]

    monkey = pytest.MonkeyPatch()
    monkey.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    try:
        cli.main(["search", "query", "--window", "0"])
    finally:
        monkey.undo()
