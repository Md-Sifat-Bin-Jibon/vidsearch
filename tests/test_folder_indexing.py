"""Folder indexing must survive unreadable files instead of aborting (issue #72)."""
import os

import numpy as np
import pytest
from PIL import Image

from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.ones(4, dtype="float32") for _ in texts]

    def encode_images(self, imgs):
        return np.zeros((len(imgs), 4), dtype="float32")


class _FakeExtractor:
    """Raises like fixed_fps does on unreadable files, yields two frames otherwise."""

    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        if "broken" in os.path.basename(path):
            raise SystemExit(f"Could not open video: {path}")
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
    vs.videos = {}
    return vs


def test_add_path_skips_broken_file_and_keeps_the_rest(tmp_path, capsys):
    (tmp_path / "broken.mp4").write_bytes(b"not a real video")
    (tmp_path / "good.mp4").write_bytes(b"not a real video either")

    vs = _vs()
    total = vs.add_path(str(tmp_path))

    assert total == 2  # only the two frames of good.mp4
    assert {m["video"] for m in vs.index.metas} == {str(tmp_path / "good.mp4")}
    assert "skipped broken.mp4" in capsys.readouterr().err


def test_add_path_reports_skipped_file_count(tmp_path, capsys):
    (tmp_path / "broken.mp4").write_bytes(b"junk")
    (tmp_path / "broken2.mkv").write_bytes(b"junk")

    assert _vs().add_path(str(tmp_path)) == 0
    assert "2 file(s) could not be fully indexed; everything else was saved" in capsys.readouterr().err


def test_add_path_no_warning_when_all_files_are_fine(tmp_path, capsys):
    (tmp_path / "good.mp4").write_bytes(b"junk")

    assert _vs().add_path(str(tmp_path)) == 2
    # "indexed N frames ..." progress lines are expected on stderr; warnings are not
    assert [line for line in capsys.readouterr().err.splitlines() if not line.startswith("indexed ")] == []


def test_add_video_explicit_broken_file_still_raises(tmp_path):
    """A file named explicitly on the command line should still fail loudly."""
    (tmp_path / "broken.mp4").write_bytes(b"junk")
    with pytest.raises(SystemExit):
        _vs().add_video(str(tmp_path / "broken.mp4"))


class _MidFileFailureExtractor(_FakeExtractor):
    """Yields two frames (enough for one full batch), then dies mid-decode."""

    def frames(self, path):
        yield 0.0, Image.new("RGB", (4, 4))
        yield 1.0, Image.new("RGB", (4, 4))
        raise SystemExit("corrupt frame data")


def test_add_path_reports_partial_frames_kept(tmp_path, capsys):
    """Frames in already-flushed batches stay in the index; the warning must say so
    instead of claiming the whole file was skipped."""
    (tmp_path / "torn.mp4").write_bytes(b"junk")

    vs = _vs()
    vs.batch_size = 2  # both frames flush before the failure
    vs.extractor = _MidFileFailureExtractor()
    total = vs.add_path(str(tmp_path))

    assert total == 0  # add_video never returned, so its frames are not in the total
    assert [m["t"] for m in vs.index.metas] == [0.0, 1.0]  # partial frames kept
    err = capsys.readouterr().err
    assert "interrupted after 2 frame(s)" in err and "torn.mp4" in err
    assert "could not be fully indexed" in err
