import numpy as np
import pytest

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.ones(3, dtype="float32") for _ in texts]

    def encode_images(self, imgs):
        return [np.ones(3, dtype="float32") for _ in imgs]


def _vs() -> VidSearch:
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.index = NumpyIndex()
    vs.index.add(
        np.array([[0.3, 0, 0], [1.0, 0, 0], [0.6, 0, 0]], dtype="float32"),
        [
            {"video": "/v/a.mp4", "t": 0.0},
            {"video": "/v/a.mp4", "t": 4.0},
            {"video": "/v/a.mp4", "t": 8.0},
        ],
    )
    vs.transcript = TranscriptIndex()
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    return vs


def test_default_sort_is_score():
    res = _vs().search("anything", k=10, mode="visual")
    assert [r["t"] for r in res] == [4.0, 8.0, 0.0]


def test_sort_time_is_chronological():
    res = _vs().search("anything", k=10, mode="visual", sort="time")
    assert [r["t"] for r in res] == [0.0, 4.0, 8.0]


def test_sort_time_keeps_top_k_by_score():
    res = _vs().search("anything", k=2, mode="visual", sort="time")
    assert [r["t"] for r in res] == [4.0, 8.0]


def test_sort_time_applies_to_image_search(tmp_path):
    from PIL import Image

    img = tmp_path / "q.png"
    Image.new("RGB", (4, 4)).save(img)
    res = _vs().search_image(str(img), k=10, sort="time")
    assert [r["t"] for r in res] == [0.0, 4.0, 8.0]


def test_invalid_sort_raises():
    with pytest.raises(ValueError, match="Unknown sort"):
        _vs().search("anything", sort="bogus")
    with pytest.raises(ValueError, match="Unknown sort"):
        _vs().search_image("q.png", sort="bogus")


def test_cli_passes_sort_to_search(monkeypatch):
    received = {}

    class _FakeIndex:
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
                   sort="score", top_per_video=None, fuzzy=False):
            received["sort"] = sort
            return [{"score": 0.9, "video": "/v/a.mp4", "t": 0.0, "time": "0:00", "source": "visual"}]

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    cli.main(["search", "query", "--sort", "time"])
    assert received["sort"] == "time"


def test_cli_default_sort_is_score(monkeypatch):
    received = {}

    class _FakeIndex:
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
                   sort="score", top_per_video=None, fuzzy=False):
            received["sort"] = sort
            return [{"score": 0.9, "video": "/v/a.mp4", "t": 0.0, "time": "0:00", "source": "visual"}]

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    cli.main(["search", "query"])
    assert received["sort"] == "score"


def test_cli_rejects_invalid_sort():
    with pytest.raises(SystemExit):
        cli.main(["search", "query", "--sort", "bogus"])
