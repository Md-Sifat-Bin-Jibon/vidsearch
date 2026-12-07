"""Tests for the --from/--to time-range filter (issue #44)."""
import numpy as np
import pytest
from PIL import Image

from vidsearch.cli import _parse_time, main
from vidsearch.core import VidSearch, time_overlaps
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.ones(5, dtype="float32") for _ in texts]

    def encode_images(self, imgs):
        return [np.ones(5, dtype="float32") for _ in imgs]


def _vs_with_visual_and_speech() -> VidSearch:
    """Visual frames spaced >3s apart so merge_hits' default window cannot collapse them.

    cat.mp4 has frames at t=0, 10, 20; dog.mp4 at t=5, 15. Speech: dog 5-6s, cat 7-8s.
    """
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.index = NumpyIndex()
    vs.index.add(
        np.eye(5, dtype="float32"),
        [
            {"video": "/v/cat.mp4", "t": 0.0},
            {"video": "/v/dog.mp4", "t": 5.0},
            {"video": "/v/cat.mp4", "t": 10.0},
            {"video": "/v/dog.mp4", "t": 15.0},
            {"video": "/v/cat.mp4", "t": 20.0},
        ],
    )
    vs.transcript = TranscriptIndex()
    vs.transcript.add("/v/dog.mp4", 5.0, 6.0, "a dog barks loudly")
    vs.transcript.add("/v/cat.mp4", 7.0, 8.0, "a cat meows")
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    return vs


def test_time_overlaps_instant_and_span():
    frame = {"t": 2.0}
    assert time_overlaps(frame, None, None)
    assert time_overlaps(frame, 2.0, None)
    assert not time_overlaps(frame, 2.1, None)
    assert time_overlaps(frame, None, 2.0)
    assert not time_overlaps(frame, None, 1.0)

    seg = {"t": 5.0, "end": 6.0}
    assert time_overlaps(seg, 5.5, 5.8)  # range inside the segment
    assert time_overlaps(seg, 5.5, 9.0)  # range starts inside the segment
    assert time_overlaps(seg, 4.0, 5.2)  # range ends inside the segment
    assert not time_overlaps(seg, 6.5, 9.0)
    assert not time_overlaps(seg, 1.0, 4.5)


def test_search_visual_time_range():
    vs = _vs_with_visual_and_speech()
    res = vs.search("anything", k=10, mode="visual", t_min=12.0)
    assert {r["t"] for r in res} == {15.0, 20.0}
    res = vs.search("anything", k=10, mode="visual", t_max=6.0)
    assert {r["t"] for r in res} == {0.0, 5.0}
    res = vs.search("anything", k=10, mode="visual", t_min=10.0, t_max=15.0)
    assert {r["t"] for r in res} == {10.0, 15.0}


def test_search_speech_time_range_overlaps_segments():
    vs = _vs_with_visual_and_speech()
    # --from 5.5 must keep the 5.0-6.0 segment: it overlaps the range even though it starts earlier
    res = vs.search("barks", k=5, mode="speech", t_min=5.5)
    assert [r["t"] for r in res] == [5.0]
    res = vs.search("barks", k=5, mode="speech", t_max=4.5)
    assert res == []


def test_search_hybrid_time_range():
    vs = _vs_with_visual_and_speech()
    res = vs.search("dog", k=10, mode="hybrid", t_min=4.0)
    assert res and all(r["t"] >= 4.0 for r in res)


def test_search_without_range_unchanged():
    vs = _vs_with_visual_and_speech()
    res = vs.search("anything", k=10, mode="visual")
    assert {r["t"] for r in res} == {0.0, 5.0, 10.0, 15.0, 20.0}


def test_search_image_time_range(tmp_path):
    vs = _vs_with_visual_and_speech()
    img = tmp_path / "q.png"
    Image.new("RGB", (4, 4)).save(img)
    res = vs.search_image(str(img), k=10, t_min=12.0)
    assert {r["t"] for r in res} == {15.0, 20.0}


def test_parse_time_formats():
    assert _parse_time("90") == 90.0
    assert _parse_time("90.5") == 90.5
    assert _parse_time("1:30") == 90.0
    assert _parse_time("1:02:05") == 3725.0
    assert _parse_time("0:00") == 0.0


def test_parse_time_rejects_garbage():
    for bad in ("abc", "1:2:3:4", "1:", ":-30"):
        with pytest.raises(Exception):
            _parse_time(bad)


def test_parse_time_rejects_negative():
    for bad in ("-5", "1:-30", "-1:00"):
        with pytest.raises(Exception):
            _parse_time(bad)


def test_cli_rejects_from_after_to():
    """--from > --to must fail with a clear message, not silently return no hits."""
    with pytest.raises(SystemExit) as e:
        main(["search", "query", "--from", "10", "--to", "5"])
    assert "--from" in str(e.value) and "--to" in str(e.value)


class _FakeIndex:
    def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
               sort="score", scoring="keyword"):
        return []


def test_cli_allows_from_equal_to(monkeypatch, capsys):
    """--from == --to is a valid instant window: validation passes and the search runs (no SigLIP load)."""
    monkeypatch.setattr("vidsearch.cli.VidSearch", type("VS", (), {"load": classmethod(lambda cls, db: _FakeIndex())}))
    main(["search", "query", "--from", "5", "--to", "5"])  # must not raise SystemExit
    assert "can never match" not in capsys.readouterr().err
