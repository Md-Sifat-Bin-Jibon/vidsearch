"""Tests for --exclude patterns when indexing folders (issue #41)."""
import os

import numpy as np
from PIL import Image

from vidsearch import cli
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
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    vs.videos = {}  # per-video manifest (size/mtime), added with --incremental
    return vs


def _folder(tmp_path):
    for name in ("sample_intro.mp4", "lecture01.mp4", "lecture02.mp4"):
        (tmp_path / name).write_bytes(b"junk")
    return tmp_path


def test_exclude_by_exact_name(tmp_path):
    vs = _vs()
    total = vs.add_path(str(_folder(tmp_path)), exclude=["sample_intro.mp4"])
    assert total == 4  # 2 frames from each remaining lecture
    assert {os.path.basename(m["video"]) for m in vs.index.metas} == {"lecture01.mp4", "lecture02.mp4"}


def test_exclude_by_glob(tmp_path):
    vs = _vs()
    total = vs.add_path(str(_folder(tmp_path)), exclude=["sample*"])
    assert total == 4
    assert {os.path.basename(m["video"]) for m in vs.index.metas} == {"lecture01.mp4", "lecture02.mp4"}


def test_exclude_multiple_patterns(tmp_path):
    vs = _vs()
    vs.add_path(str(_folder(tmp_path)), exclude=["sample*", "lecture01.mp4"])
    assert {os.path.basename(m["video"]) for m in vs.index.metas} == {"lecture02.mp4"}


def test_exclude_path_glob(tmp_path):
    vs = _vs()
    _folder(tmp_path)
    sub = tmp_path / "raw"
    sub.mkdir()
    (sub / "take1.mp4").write_bytes(b"junk")
    vs.add_path(str(tmp_path), exclude=["*/raw/*"])
    assert {os.path.basename(m["video"]) for m in vs.index.metas} == {
        "sample_intro.mp4", "lecture01.mp4", "lecture02.mp4"
    }


def test_exclude_case_insensitive_name(tmp_path):
    vs = _vs()
    vs.add_path(str(_folder(tmp_path)), exclude=["SAMPLE_INTRO.MP4"])
    assert {os.path.basename(m["video"]) for m in vs.index.metas} == {"lecture01.mp4", "lecture02.mp4"}


def test_no_exclude_indexes_everything(tmp_path):
    vs = _vs()
    vs.add_path(str(_folder(tmp_path)))
    assert len(vs.index.metas) == 6


def test_exclude_without_match_indexes_everything(tmp_path):
    vs = _vs()
    vs.add_path(str(_folder(tmp_path)), exclude=["nothing*"])
    assert len(vs.index.metas) == 6


def test_cli_passes_exclude_to_add_path(monkeypatch):
    received = {}

    class _Recorder:
        def __init__(self, **kwargs):
            received["kwargs"] = kwargs

        def add_path(self, path, exclude=None, workers=1, incremental=False, save_to=None):
            received["exclude"] = exclude

        def save(self, out):
            pass

    monkeypatch.setattr(cli, "VidSearch", _Recorder)
    cli.main(["index", "videos/", "--exclude", "sample*", "--exclude", "*_raw.mp4"])
    assert received["exclude"] == ["sample*", "*_raw.mp4"]
