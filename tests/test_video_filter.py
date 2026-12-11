"""Tests for the --video name/glob filter (issue #45)."""
import numpy as np
import pytest

from vidsearch import cli
from vidsearch.core import VidSearch, match_video
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


def test_match_video_basename_and_case():
    assert match_video("/data/lectures/Lecture01.MP4", ["lecture01.mp4"])
    assert not match_video("/data/lectures/Lecture01.MP4", ["lecture02.mp4"])


def test_match_video_globs():
    assert match_video("/data/lectures/lecture01.mp4", ["lecture*"])
    assert match_video("/data/lectures/lecture01.mp4", ["*.mp4"])
    assert match_video("/data/2024/lecture01.mp4", ["*/2024/*"])
    assert not match_video("/data/lectures/lecture01.mp4", ["*.mkv"])


def _vs_with_visual_and_speech():
    """VidSearch instance with stub encoder, visual hits in two videos, speech in one."""
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.index = NumpyIndex()
    vs.index.add(
        np.eye(4, dtype="float32"),
        [
            {"video": "/v/cat.mp4", "t": 0.0},
            {"video": "/v/dog.mp4", "t": 1.0},
            {"video": "/v/dog.mp4", "t": 2.0},
            {"video": "/v/cat.mp4", "t": 3.0},
        ],
    )
    vs.transcript = TranscriptIndex()
    vs.transcript.add("/v/dog.mp4", 5.0, 6.0, "a dog barks loudly")
    vs.transcript.add("/v/cat.mp4", 7.0, 8.0, "a cat meows")
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    vs.semantic_model = None
    return vs


class _StubEncoder:
    def encode_text(self, texts):
        return [np.ones(4, dtype="float32") for _ in texts]

    def encode_images(self, imgs):
        return [np.ones(4, dtype="float32") for _ in imgs]


def test_search_visual_filter_by_name():
    vs = _vs_with_visual_and_speech()
    res = vs.search("anything", k=5, mode="visual", videos=["dog.mp4"])
    assert res and all(r["video"] == "/v/dog.mp4" for r in res)


def test_search_visual_filter_by_glob():
    vs = _vs_with_visual_and_speech()
    res = vs.search("anything", k=5, mode="visual", videos=["cat*"])
    assert res and all(r["video"] == "/v/cat.mp4" for r in res)


def test_search_speech_filter():
    vs = _vs_with_visual_and_speech()
    res = vs.search("dog barks", k=5, mode="speech", videos=["cat.mp4"])
    assert res == []
    res = vs.search("dog barks", k=5, mode="speech", videos=["dog*"])
    assert [r["video"] for r in res] == ["/v/dog.mp4"]


def test_search_hybrid_filter_covers_both_sources():
    vs = _vs_with_visual_and_speech()
    res = vs.search("dog", k=10, mode="hybrid", videos=["dog.mp4"])
    assert res and all(r["video"] == "/v/dog.mp4" for r in res)


def test_search_no_filter_unchanged():
    vs = _vs_with_visual_and_speech()
    res = vs.search("anything", k=5, mode="visual")
    assert {r["video"] for r in res} == {"/v/cat.mp4", "/v/dog.mp4"}


def test_search_filter_matches_nothing():
    vs = _vs_with_visual_and_speech()
    assert vs.search("anything", k=5, mode="visual", videos=["zebra.mp4"]) == []


@pytest.mark.parametrize("mode", ["visual", "speech", "text", "hybrid", "auto"])
def test_per_video_cap_finds_lower_ranked_videos(mode):
    vs = _vs_with_visual_and_speech()
    vs.index = NumpyIndex()
    for n in range(56):
        video = "long.mp4" if n < 55 else "short.mp4"
        vs.index.add(np.array([[1 - n / 100, 0, 0, 0]], dtype="float32"), [{"video": video, "t": n * 5}])
        vs.transcript.add(video, n * 5, n * 5 + 1, "shared")
        vs.screen_text.add(video, n * 5, n * 5 + 1, "shared")
    results = vs.search("shared", k=2, mode=mode, videos=["*.mp4"], top_per_video=1)
    assert [hit["video"] for hit in results] == ["long.mp4", "short.mp4"]
    filtered = vs.search("shared", k=2, mode=mode, videos=["short*"], top_per_video=1)
    assert [hit["video"] for hit in filtered] == ["short.mp4"]

    two_per_video = vs.search("shared", k=3, mode=mode, top_per_video=2)
    assert [hit["video"] for hit in two_per_video] == ["long.mp4", "long.mp4", "short.mp4"]


def test_cli_rejects_zero_per_video_cap():
    with pytest.raises(SystemExit, match="--top-per-video must be at least 1"):
        cli.main(["search", "shared", "--top-per-video", "0"])
