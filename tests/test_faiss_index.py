import numpy as np
import pytest

from vidsearch.indexes.faiss_index import FaissIndex


@pytest.fixture(autouse=True)
def _require_faiss():
    pytest.importorskip("faiss")


def _metas(n):
    return [{"video": "x", "t": i} for i in range(n)]


def test_search_returns_best_match_first():
    idx = FaissIndex()
    v = np.eye(3, dtype="float32")
    idx.add(v, _metas(3))
    score, meta = idx.search(v[1], 1)[0]
    assert meta["t"] == 1
    assert score == pytest.approx(1.0)


def test_add_in_batches_keeps_metas_aligned():
    idx = FaissIndex()
    v = np.eye(3, dtype="float32")
    idx.add(v[:2], _metas(3)[:2])
    idx.add(v[2:], _metas(3)[2:])
    assert idx.search(v[2], 1)[0][1]["t"] == 2


def test_search_on_empty_index_returns_nothing():
    assert FaissIndex().search(np.ones(3, dtype="float32"), 3) == []


def test_k_larger_than_index_drops_padding_results():
    idx = FaissIndex()
    v = np.eye(3, dtype="float32")
    idx.add(v, _metas(3))
    assert len(idx.search(v[0], 5)) == 3


def test_save_and_load_roundtrip(tmp_path):
    idx = FaissIndex()
    v = np.eye(3, dtype="float32")
    idx.add(v, _metas(3))
    idx.save(tmp_path / "idx")
    loaded = FaissIndex.load(tmp_path / "idx")
    assert loaded.search(v[2], 1)[0][1]["t"] == 2
