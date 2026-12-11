"""--dedup drops near-identical frames while indexing (issue #96)."""
import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch, _cosine
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex

DIM = 6


class _ColorEncoder:
    """Maps each frame to a fixed one-hot vector based on its top-left pixel color."""

    def encode_text(self, texts):
        return np.ones((len(texts), DIM), dtype="float32")

    def encode_images(self, imgs):
        vecs = np.zeros((len(imgs), DIM), dtype="float32")
        for i, img in enumerate(imgs):
            vecs[i, img.getpixel((0, 0))[0] % DIM] = 1.0
        return vecs


class _VecEncoder:
    """Hands out preset vectors in frame order, for testing exact threshold values."""

    def __init__(self, vectors):
        self._vectors = vectors

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32")

    def encode_images(self, imgs):
        return np.stack(self._vectors[: len(imgs)])


class _SeqExtractor:
    """Yields a fixed list of (t, image) frames regardless of the path."""

    def __init__(self, frames, fps=1.0):
        self._frames, self.fps = frames, fps

    def frames(self, path):
        yield from self._frames


def _vs(dedup=0.0, batch_size=32, encoder=None, frames=None):
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = encoder or _ColorEncoder()
    vs.extractor = _SeqExtractor(frames or [])
    vs.batch_size = batch_size
    vs.index = NumpyIndex()
    vs.transcriber = None
    vs.transcript = TranscriptIndex()
    vs.ocr = None
    vs.ocr_every = 2.0
    vs.dedup = dedup
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    vs.videos = {}  # per-video manifest (size/mtime), added with --incremental
    return vs


def _frame(color, t):
    return t, Image.new("RGB", (4, 4), color)


RED, BLUE = (255, 0, 0), (0, 0, 255)


def test_cosine_helper_basics():
    assert _cosine(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert _cosine(np.array([1.0, 0.0]), np.array([0.0, 3.0])) == 0.0
    assert _cosine(np.array([0.0, 0.0]), np.array([1.0, 0.0])) == 0.0  # zero vector never matches


def test_dedup_disabled_keeps_every_frame(capsys):
    frames = [_frame(RED, 0.0), _frame(RED, 1.0), _frame(RED, 2.0)]
    vs = _vs(dedup=0.0, frames=frames)

    assert vs.add_video("v.mp4") == 3
    assert len(vs.index.metas) == 3
    assert "near-duplicate" not in capsys.readouterr().out


def test_identical_frames_are_deduped_and_reported(capsys):
    frames = [_frame(RED, 0.0), _frame(RED, 1.0), _frame(RED, 2.0), _frame(BLUE, 3.0)]
    vs = _vs(dedup=0.98, frames=frames)

    assert vs.add_video("v.mp4") == 2  # one red + one blue
    assert [m["t"] for m in vs.index.metas] == [0.0, 3.0]  # the scene change survives
    assert "indexed 2 frames from v.mp4 (skipped 2 near-duplicate(s))" in capsys.readouterr().out


def test_dedup_carries_across_batch_boundaries(capsys):
    frames = [_frame(RED, float(t)) for t in range(3)]  # three identical frames
    vs = _vs(dedup=0.98, batch_size=1, frames=frames)  # every frame is its own batch

    assert vs.add_video("v.mp4") == 1  # only the first frame survives, across all three batches
    assert [m["t"] for m in vs.index.metas] == [0.0]
    assert "skipped 2 near-duplicate(s)" in capsys.readouterr().out


def test_dedup_respects_the_threshold():
    a, b = np.array([1.0, 0.0], dtype="float32"), np.array([0.6, 0.8], dtype="float32")  # cos = 0.6
    enc = _VecEncoder([a, b])

    vs = _vs(dedup=0.5, encoder=enc, frames=[_frame(RED, 0.0), _frame(BLUE, 1.0)])
    assert vs.add_video("v.mp4") == 1  # 0.6 > 0.5: dropped

    vs = _vs(dedup=0.7, encoder=enc, frames=[_frame(RED, 0.0), _frame(BLUE, 1.0)])
    assert vs.add_video("v.mp4") == 2  # 0.6 <= 0.7: kept


def test_dedup_never_compares_across_videos(tmp_path, capsys):
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).write_bytes(b"junk")
    frames = [_frame(RED, 0.0), _frame(RED, 1.0)]
    vs = _vs(dedup=0.98)
    vs.extractor = _SeqExtractor(frames)

    assert vs.add_path(str(tmp_path)) == 2  # each video keeps its first frame
    assert {m["video"] for m in vs.index.metas} == {str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")}


def test_invalid_dedup_values_are_rejected():
    with pytest.raises(ValueError):
        VidSearch(dedup=1.5)
    with pytest.raises(ValueError):
        VidSearch(dedup=-0.1)
    with pytest.raises(ValueError):
        VidSearch(dedup=1.0)


def test_cli_dedup_flag_reaches_the_indexer(monkeypatch):
    calls = {}

    class _Recorder:
        def __init__(self, **kwargs):
            calls["ctor"] = kwargs

        def add_path(self, path, *a, **kw):
            pass

        def save(self, out):
            pass

    monkeypatch.setattr(cli, "VidSearch", _Recorder)

    cli.main(["index", "v.mp4", "--dedup", "0.98"])
    assert calls["ctor"]["dedup"] == 0.98
    cli.main(["index", "v.mp4"])
    assert calls["ctor"]["dedup"] == 0.0

    with pytest.raises(SystemExit):
        cli.main(["index", "v.mp4", "--dedup", "1.5"])
