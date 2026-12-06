import numpy as np

from vidsearch.indexes.numpy_index import NumpyIndex


def _metas(n):
    return [{"video": "x", "t": i} for i in range(n)]


def test_search_on_empty_index_returns_nothing():
    assert NumpyIndex().search(np.ones(3, dtype="float32"), 3) == []


def test_add_in_batches_keeps_metas_aligned():
    idx = NumpyIndex()
    v = np.eye(3, dtype="float32")
    idx.add(v[:2], _metas(3)[:2])
    idx.add(v[2:], _metas(3)[2:])
    assert idx.search(v[2], 1)[0][1]["t"] == 2


def test_k_larger_than_index_returns_every_vector():
    idx = NumpyIndex()
    v = np.eye(3, dtype="float32")
    idx.add(v, _metas(3))
    assert len(idx.search(v[0], 10)) == 3
