"""`vidsearch remove <video>` must drop every frame/segment of one video (issue #39)."""
import json
import os

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.registry import register_encoder, register_extractor


@register_encoder("fake_rm_enc")
class FakeEncoder(Encoder):
    """Offline stand-in: everything maps to the same unit vector."""

    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_extractor("fake_rm_frames")
class FakeExtractor(Extractor):
    """Offline stand-in: 3 frames per video, no real video files needed."""

    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        for i in range(3):
            yield i / self.fps, Image.new("RGB", (4, 4))


def _build(tmp_path):
    """Index two videos + speech + on-screen text, and save to tmp_path/index."""
    a, b = str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")
    vs = VidSearch(encoder="fake_rm_enc", extractor="fake_rm_frames", fps=2.0)
    vs.add_video(a, verbose=False)
    vs.add_video(b, verbose=False)
    vs.transcript.add(a, 0.0, 2.0, "hello world")
    vs.transcript.add(b, 0.0, 2.0, "other talk")
    vs.screen_text.add(a, 0.0, 2.0, "SCREEN TEXT A")
    vs.save(str(tmp_path / "index"))
    return vs, a, b, str(tmp_path / "index")


def test_remove_by_exact_path_keeps_the_other_video(tmp_path):
    vs, a, b, db = _build(tmp_path)

    counts = vs.remove_video(a)

    assert counts == {"video": os.path.abspath(a), "frames": 3, "speech": 1, "screen": 1}
    assert vs.index.videos() == [os.path.abspath(b)]
    assert len(vs.transcript) == 1 and len(vs.screen_text) == 0


def test_removed_vectors_are_gone_from_the_matrix(tmp_path):
    vs, a, b, db = _build(tmp_path)

    vs.remove_video(a)

    assert vs.index.vecs.shape == (3, 2)  # only b.mp4's frames remain
    hits = vs.index.search(vs.index.vecs[0], 10)
    assert {h[1]["video"] for h in hits} == {os.path.abspath(b)}


def test_remove_by_unique_suffix(tmp_path):
    vs, a, b, db = _build(tmp_path)

    counts = vs.remove_video("b.mp4")

    assert counts["frames"] == 3
    assert vs.index.videos() == [os.path.abspath(a)]


def test_ambiguous_suffix_is_rejected(tmp_path):
    vs, a, b, db = _build(tmp_path)
    c = str(tmp_path / "sub" / "a.mp4")  # same basename as a.mp4, different folder
    vs.add_video(c, verbose=False)

    with pytest.raises(SystemExit) as e:
        vs.remove_video("a.mp4")
    assert "matches 2 videos" in str(e.value) and "a.mp4" in str(e.value)


def test_unknown_video_errors_cleanly(tmp_path):
    vs, a, b, db = _build(tmp_path)

    with pytest.raises(SystemExit) as e:
        vs.remove_video(str(tmp_path / "nope.mp4"))
    assert "not in this index" in str(e.value)


def test_save_drops_stale_transcript_file_after_full_removal(tmp_path):
    """Removing the only video with speech must delete transcript.json, not leave
    stale segments that the next load would resurrect."""
    vs, a, b, db = _build(tmp_path)
    vs.remove_video(a)
    vs.remove_video(b)
    vs.save(db)

    assert not os.path.exists(os.path.join(db, "transcript.json"))
    reloaded = VidSearch.load(db)
    assert len(reloaded.transcript) == 0


def test_cli_remove_end_to_end(tmp_path, capsys):
    vs, a, b, db = _build(tmp_path)

    cli.main(["remove", "a.mp4", "--db", db])

    out = capsys.readouterr().out
    assert "removed" in out and "3 frames" in out and "saved index to" in out
    reloaded = VidSearch.load(db)
    assert reloaded.index.videos() == [os.path.abspath(b)]


def test_remove_is_persisted_to_metas_json(tmp_path):
    vs, a, b, db = _build(tmp_path)
    vs.remove_video(a)
    vs.save(db)

    with open(os.path.join(db, "metas.json")) as f:
        metas = json.load(f)["metas"]
    assert all(m["video"] != os.path.abspath(a) for m in metas)


def test_faiss_remove_matches_numpy_semantics(tmp_path):
    pytest.importorskip("faiss")
    from vidsearch.indexes.faiss_index import FaissIndex

    idx = FaissIndex()
    vecs = np.ones((6, 2), dtype="float32")
    idx.add(vecs[:3], [{"video": "a.mp4", "t": t} for t in range(3)])
    idx.add(vecs[3:], [{"video": "b.mp4", "t": t} for t in range(3)])

    assert idx.remove_video("a.mp4") == 3
    assert idx.videos() == ["b.mp4"]
    assert idx.index.ntotal == 3
    assert idx.index.d == 2  # rebuilt with the same dimension
