"""Tests for the indexing progress bar (issue #9)."""
import numpy as np
from PIL import Image

from vidsearch import core
from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.ones(4, dtype="float32") for _ in texts]

    def encode_images(self, imgs):
        return np.zeros((len(imgs), 4), dtype="float32")


class _FakeExtractor:
    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        yield 0.0, Image.new("RGB", (4, 4))
        yield 1.0, Image.new("RGB", (4, 4))


def _vs() -> VidSearch:
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.extractor = _FakeExtractor()
    vs.batch_size = 32
    vs.index = NumpyIndex()
    vs.transcriber = None
    vs.transcript = TranscriptIndex()
    vs.ocr = None
    vs.ocr_every = 2.0
    vs.dedup = 0.0
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    return vs


def test_add_video_wraps_frames_in_progress_bar(monkeypatch):
    calls = {}

    def fake_tqdm(iterable, **kwargs):
        calls.update(kwargs)
        return iterable

    monkeypatch.setattr(core, "tqdm", fake_tqdm)
    n = _vs().add_video("/v/clip.mp4")
    assert n == 2  # frames are still indexed
    assert calls["unit"] == "frame"
    assert calls["desc"] == "clip.mp4"
    assert calls["disable"] is None  # bar auto-hides on non-TTY output


def test_add_video_without_tqdm_still_works(monkeypatch):
    monkeypatch.setattr(core, "tqdm", None)  # simulate a broken/absent tqdm install
    assert _vs().add_video("/v/clip.mp4") == 2


def test_quiet_add_video_shows_no_bar(monkeypatch):
    called = []
    monkeypatch.setattr(core, "tqdm", lambda it, **kw: called.append(kw) or it)
    _vs().add_video("/v/clip.mp4", verbose=False)
    assert called == []
