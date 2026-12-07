import json
import sys

import numpy as np
import pytest

from vidsearch.indexes.faiss_index import FaissHnswIndex, FaissIvfIndex
from vidsearch.registry import INDEXES

faiss = pytest.importorskip("faiss", reason='faiss extra not installed: pip install "vidsearch[faiss]"')


def _clustered_vectors(n, d, seed=0):
    """Unit vectors drawn from 50 tight clusters, like frames of similar scenes."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((50, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    take = rng.integers(0, 50, n)
    vecs = centers[take] + 0.1 * rng.standard_normal((n, d))
    return (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)).astype("float32")


def _exact_top_k(vecs, query, k):
    return set(np.argsort(-(vecs @ query))[:k].tolist())


def _metas(n):
    return [{"video": "/v.mp4", "t": float(i)} for i in range(n)]


def test_ann_backends_are_registered():
    assert INDEXES["faiss-hnsw"] is FaissHnswIndex
    assert INDEXES["faiss-ivf"] is FaissIvfIndex


def test_missing_faiss_raises_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "faiss", None)
    with pytest.raises(SystemExit, match=r"vidsearch\[faiss\]"):
        FaissHnswIndex()
    with pytest.raises(SystemExit, match=r"vidsearch\[faiss\]"):
        FaissIvfIndex()


@pytest.mark.parametrize("cls", [FaissHnswIndex, FaissIvfIndex])
def test_ann_add_search_in_small_batches(cls):
    vecs = _clustered_vectors(15, 16)
    idx = cls()
    for start in range(0, 15, 5):
        metas = _metas(15)
        idx.add(vecs[start:start + 5], metas[start:start + 5])

    for i in range(3):
        hits = idx.search(vecs[i], k=15)
        assert len(hits) == 15
        assert hits[0][1]["t"] == float(i)  # every vector is its own best match
        assert hits[0][0] == pytest.approx(1.0, abs=1e-4)

    assert idx.search(vecs[0], k=100) == idx.search(vecs[0], k=15)  # k > count clamps safely


@pytest.mark.parametrize(
    "make_index",
    [FaissHnswIndex, lambda: FaissIvfIndex(nlist=1, nprobe=1)],  # one IVF cell: exhaustive, load/save is what is tested
    ids=["hnsw", "ivf"],
)
def test_ann_save_load_roundtrip(make_index, tmp_path):
    vecs = _clustered_vectors(40, 16)
    idx = make_index()
    idx.add(vecs, _metas(40))
    idx.save(tmp_path)

    with open(tmp_path / "metas.json") as f:
        assert json.load(f)["index"] == idx.name

    loaded = type(idx).load(tmp_path)
    hits = loaded.search(vecs[7], k=5)
    assert len(hits) == 5
    assert hits[0][1]["t"] == 7.0
    assert hits[0][0] == pytest.approx(1.0, abs=1e-4)

    loaded.add(vecs[:3], [{"video": "/v.mp4", "t": 100.0 + i} for i in range(3)])  # keeps growing after load
    assert len(loaded.search(vecs[0], k=50)) == 43


def test_ivf_buffers_until_enough_points_then_trains_once():
    small = _clustered_vectors(100, 16)
    idx = FaissIvfIndex()
    idx.add(small, _metas(100))
    assert idx.index is None  # below _TRAIN_MIN: search builds and trains on the spot
    assert len(idx.search(small[0], k=10)) == 10
    assert idx.index is not None and idx.index.nlist <= 100

    big = _clustered_vectors(FaissIvfIndex._TRAIN_MIN, 8)
    idx2 = FaissIvfIndex()
    for start in range(0, len(big), 1024):
        idx2.add(big[start:start + 1024], [{"video": "/v.mp4", "t": 0.0}] * 1024)
    assert idx2.index is not None  # the training threshold was reached during add
    assert idx2.index.nlist == min(1024, round(4 * len(big) ** 0.5))
    assert len(idx2.search(big[0], k=10)) == 10


@pytest.mark.parametrize("cls", [FaissHnswIndex, FaissIvfIndex])
def test_ann_recall_close_to_exact_search(cls):
    vecs = _clustered_vectors(2000, 32, seed=1)
    queries = vecs[::100]  # search for frames that were indexed (the usual case)
    idx = cls()
    idx.add(vecs, _metas(2000))

    for q in queries:
        hits = idx.search(q, k=10)
        assert len(hits) == 10
        recall = len({m["t"] for _, m in hits} & _exact_top_k(vecs, q, 10)) / 10
        assert recall >= 0.9, f"{cls.name} recall@10 too low: {recall}"
