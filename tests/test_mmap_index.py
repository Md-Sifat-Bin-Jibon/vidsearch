"""NumpyIndex.load memory-maps vectors.npy so huge indexes do not fit in RAM (issue #98)."""
import numpy as np
from PIL import Image

from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.registry import register_encoder, register_extractor

DIM = 64


@register_encoder("fake_mmap_enc")
class FakeEncoder(Encoder):
    """Offline stand-in: deterministic unit vectors so search results are stable."""

    def encode_images(self, images):
        return np.tile(np.arange(len(images), dtype="float32")[:, None] / len(images), (1, DIM)) + 1e-4

    def encode_text(self, texts):
        return np.ones((len(texts), DIM), dtype="float32") / np.sqrt(DIM)


@register_extractor("fake_mmap_frames")
class FakeExtractor(Extractor):
    """Offline stand-in: yield 3 tiny frames for any path, no video files needed."""

    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        for i in range(3):
            yield i / self.fps, Image.new("RGB", (4, 4))


def _vectors(n=64):
    rng = np.random.RandomState(5)
    x = rng.randn(n, DIM).astype("float32")
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _save(tmp_path, x):
    idx = NumpyIndex()
    idx.add(x, [{"video": "v.mp4", "t": float(i)} for i in range(len(x))])
    idx.save(str(tmp_path))
    return idx


def test_loaded_vectors_are_a_read_only_memmap(tmp_path):
    x = _vectors()
    _save(tmp_path, x)
    loaded = NumpyIndex.load(str(tmp_path))
    assert isinstance(loaded.vecs, np.memmap)
    assert loaded.vecs.flags.writeable is False
    assert loaded.vecs.dtype == np.float32


def test_mmap_search_matches_in_memory_search(tmp_path):
    x = _vectors()
    in_memory = _save(tmp_path, x)
    loaded = NumpyIndex.load(str(tmp_path))
    rng = np.random.RandomState(9)
    for _ in range(20):
        q = x[rng.randint(len(x))] + 0.01 * rng.randn(DIM).astype("float32")
        q /= np.linalg.norm(q)
        assert in_memory.search(q, 10) == loaded.search(q, 10)


def test_mmap_index_can_be_extended_and_resaved(tmp_path):
    x = _vectors(16)
    _save(tmp_path, x)
    loaded = NumpyIndex.load(str(tmp_path))
    loaded.add(_vectors(24)[16:], [{"video": "v.mp4", "t": float(i)} for i in range(16, 24)])
    loaded.save(str(tmp_path))
    again = NumpyIndex.load(str(tmp_path))
    assert len(again.metas) == 24
    assert np.allclose(np.asarray(again.vecs), np.vstack([x, _vectors(24)[16:]]))


def test_mmap_index_can_be_saved_to_another_path(tmp_path):
    x = _vectors(16)
    source, target = tmp_path / "source", tmp_path / "target"
    original = _save(source, x)
    loaded = NumpyIndex.load(str(source))
    loaded.save(str(target))
    copied = NumpyIndex.load(str(target))
    assert copied.metas == original.metas
    np.testing.assert_array_equal(copied.vecs, x)
    assert (source / "vectors.npy").read_bytes() == (target / "vectors.npy").read_bytes()


def test_vidsearch_load_keeps_mmap_and_search_works(tmp_path):
    vs = VidSearch(encoder="fake_mmap_enc", extractor="fake_mmap_frames")
    vs.add_video("a.mp4", verbose=False)
    vs.save(str(tmp_path))
    loaded = VidSearch.load(str(tmp_path))  # default load_encoder=True; fake encoder needs no download
    assert isinstance(loaded.index.vecs, np.memmap)
    hits = loaded.search("anything", k=3, window=0)  # window=0 keeps the 3 distinct frames unmerged
    assert len(hits) == 3
