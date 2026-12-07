"""--fp16-index: float16 on-disk storage for numpy/faiss vectors, float32 at load (issue #97)."""
import os

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.indexes.faiss_index import FaissIndex
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.registry import register_encoder, register_extractor

DIM = 64
N = 4096


@register_encoder("fake_fp16_enc")
class FakeEncoder(Encoder):
    """Offline stand-in: deterministic unit vectors so search results are stable."""

    def encode_images(self, images):
        return np.tile(np.arange(len(images), dtype="float32")[:, None] / len(images), (1, DIM)) + 1e-4

    def encode_text(self, texts):
        return np.ones((len(texts), DIM), dtype="float32") / np.sqrt(DIM)


@register_extractor("fake_fp16_frames")
class FakeExtractor(Extractor):
    """Offline stand-in: yield 3 tiny frames for any path, no video files needed."""

    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        for i in range(3):
            yield i / self.fps, Image.new("RGB", (4, 4))


def _unit_vectors():
    rng = np.random.RandomState(7)
    x = rng.randn(N, DIM).astype("float32")
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _save_fp32_and_fp16(tmp_path, x):
    a = NumpyIndex()
    a.add(x, [{"video": "v.mp4", "t": float(i)} for i in range(len(x))])
    a.save(str(tmp_path / "fp32"))
    b = NumpyIndex(fp16=True)
    b.add(x, [{"video": "v.mp4", "t": float(i)} for i in range(len(x))])
    b.save(str(tmp_path / "fp16"))
    return tmp_path / "fp32" / "vectors.npy", tmp_path / "fp16" / "vectors.npy"


def test_numpy_fp16_roughly_halves_file_size(tmp_path):
    p32, p16 = _save_fp32_and_fp16(tmp_path, _unit_vectors())
    s32, s16 = os.path.getsize(p32), os.path.getsize(p16)
    assert s16 < 0.6 * s32
    assert s16 > 0.4 * s32  # sanity: not accidentally empty


def test_numpy_fp16_load_casts_back_to_float32(tmp_path):
    p32, p16 = _save_fp32_and_fp16(tmp_path, _unit_vectors())
    on_disk = np.load(p16)
    assert on_disk.dtype == np.float16
    loaded = NumpyIndex.load(str(tmp_path / "fp16"))
    assert loaded.vecs.dtype == np.float32
    assert loaded.fp16 is True
    expected = np.load(p32)
    assert np.allclose(loaded.vecs, expected, atol=1e-2)


def test_numpy_fp16_search_results_match_float32(tmp_path):
    x = _unit_vectors()
    p32, _ = _save_fp32_and_fp16(tmp_path, x)
    idx32 = NumpyIndex.load(str(tmp_path / "fp32"))
    idx16 = NumpyIndex.load(str(tmp_path / "fp16"))
    q = x[0] + 0.01 * np.random.RandomState(1).randn(DIM).astype("float32")
    q /= np.linalg.norm(q)
    r32, r16 = idx32.search(q, 10), idx16.search(q, 10)
    assert [m["t"] for _, m in r32] == [m["t"] for _, m in r16]
    assert all(abs(s1 - s2) < 1e-2 for (s1, _), (s2, _) in zip(r32, r16))


def test_numpy_default_stores_float32(tmp_path):
    a = NumpyIndex()
    a.add(_unit_vectors()[:8], [{"video": "v.mp4", "t": 0.0}] * 8)
    a.save(str(tmp_path))
    assert np.load(tmp_path / "vectors.npy").dtype == np.float32
    loaded = NumpyIndex.load(str(tmp_path))
    assert loaded.fp16 is False


def test_extended_fp16_index_stays_fp16(tmp_path):
    a = NumpyIndex(fp16=True)
    a.add(_unit_vectors()[:16], [{"video": "v.mp4", "t": float(i)} for i in range(16)])
    a.save(str(tmp_path))
    loaded = NumpyIndex.load(str(tmp_path))
    assert loaded.fp16 is True
    loaded.add(_unit_vectors()[16:24], [{"video": "v.mp4", "t": float(i)} for i in range(16, 24)])
    loaded.save(str(tmp_path))
    assert np.load(tmp_path / "vectors.npy").dtype == np.float16
    assert NumpyIndex.load(str(tmp_path)).fp16 is True


def test_vidsearch_plumbs_fp16_flag_to_numpy_backend():
    vs = VidSearch(encoder="fake_fp16_enc", extractor="fake_fp16_frames", index="numpy", fp16_index=True)
    assert vs.index.fp16 is True
    vs = VidSearch(encoder="fake_fp16_enc", extractor="fake_fp16_frames", index="numpy")
    assert vs.index.fp16 is False


def test_cli_passes_fp16_index_flag(monkeypatch):
    class _Recorder:
        last_kwargs = {}

        def __init__(self, **kwargs):
            _Recorder.last_kwargs = kwargs

        def add_path(self, path, exclude=None, workers=1, incremental=False, save_to=None):
            pass

        def save(self, out):
            pass

    monkeypatch.setattr(cli, "VidSearch", _Recorder)
    cli.main(["index", "whatever.mp4", "--fp16-index"])
    assert _Recorder.last_kwargs["fp16_index"] is True
    cli.main(["index", "whatever.mp4"])
    assert _Recorder.last_kwargs["fp16_index"] is False


def test_faiss_fp16_scores_and_roundtrip(tmp_path):
    pytest.importorskip("faiss")
    x = _unit_vectors()
    flat = FaissIndex()
    flat.add(x, [{"video": "v.mp4", "t": float(i)} for i in range(len(x))])
    sq = FaissIndex(fp16=True)
    sq.add(x, [{"video": "v.mp4", "t": float(i)} for i in range(len(x))])
    sq.save(str(tmp_path))
    loaded = FaissIndex.load(str(tmp_path))
    assert loaded.fp16 is True  # quantizer type is preserved by the faiss file
    q = x[0].copy()
    recall, score_delta = 0, 0.0
    rng = np.random.RandomState(3)
    for _ in range(50):
        q = x[rng.randint(len(x))] + 0.01 * rng.randn(DIM).astype("float32")
        q /= np.linalg.norm(q)
        t_flat = [m["t"] for _, m in flat.search(q, 5)]
        t_sq = [m["t"] for _, m in loaded.search(q, 5)]
        recall += len(set(t_flat) & set(t_sq)) / 5.0
        s_flat = flat.search(q, 1)[0][0]
        s_sq = loaded.search(q, 1)[0][0]
        score_delta += abs(s_flat - s_sq)
    assert recall / 50.0 >= 0.95  # fp16 rounding must not change the top-5
    assert score_delta / 50.0 < 5e-3
