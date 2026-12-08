import json
import os
import sys
import types

import numpy as np
import pytest

from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.indexes.lancedb_index import LanceDbIndex
from vidsearch.registry import INDEXES, register_encoder


class _FakeTable:
    """JSON-on-disk stand-in for a LanceDB table with cosine/L2 search."""

    def __init__(self, db, name):
        self._db = db
        self.name = name
        self._rows = []

    def _file(self):
        return self._db._file(self.name)

    def _load(self):
        if os.path.isfile(self._file()):
            with open(self._file()) as f:
                self._rows = json.load(f)
        else:
            self._rows = []

    def _flush(self):
        os.makedirs(os.path.dirname(self._file()), exist_ok=True)
        with open(self._file(), "w") as f:
            json.dump(self._rows, f)

    def count_rows(self):
        self._load()
        return len(self._rows)

    def add(self, rows):
        self._load()
        self._rows.extend(list(rows))
        self._flush()

    def to_arrow(self):
        self._load()
        return types.SimpleNamespace(to_pylist=lambda: list(self._rows))

    def search(self, query):
        return _FakeQuery(self, query)


class _FakeQuery:
    def __init__(self, table, query):
        self._table = table
        self._query = [float(v) for v in query]
        self._metric = "l2"
        self._limit = None

    def metric(self, m):
        self._metric = m
        return self

    def limit(self, k):
        self._limit = k
        return self

    def to_list(self):
        self._table._load()
        q = np.asarray(self._query, dtype="float32")
        scored = []
        for r in self._table._rows:
            v = np.asarray(r["vector"], dtype="float32")
            if self._metric == "cosine":
                qn = q / (np.linalg.norm(q) or 1.0)
                vn = v / (np.linalg.norm(v) or 1.0)
                dist = 1.0 - float(vn @ qn)
            else:
                dist = float(np.sum((v - q) ** 2))
            scored.append((dist, r))
        scored.sort(key=lambda t: t[0])
        if self._limit is not None:
            scored = scored[: self._limit]
        return [dict(r, _distance=d) for d, r in scored]


class _FakeDatabase:
    """Directory-backed stand-in for `lancedb.connect(path)`."""

    def __init__(self, path):
        self._path = os.fspath(path)

    def _file(self, name):
        return os.path.join(self._path, f"{name}.json")

    def create_table(self, name, data=None, mode="create"):
        if mode == "overwrite" or not os.path.isfile(self._file(name)):
            table = _FakeTable(self, name)
            table._rows = list(data or [])
            table._flush()
            return table
        raise ValueError(f"Table '{name}' already exists (mode={mode})")

    def open_table(self, name):
        if not os.path.isfile(self._file(name)):
            raise FileNotFoundError(f"Table '{name}' does not exist")
        return _FakeTable(self, name)

    def list_tables(self):
        names = [os.path.splitext(f)[0] for f in os.listdir(self._path) if f.endswith(".json")]
        return iter(names)


def _make_fake_lancedb():
    mod = types.ModuleType("lancedb")
    mod.connect = lambda path: _FakeDatabase(path)
    return mod


@pytest.fixture
def fake_lancedb(monkeypatch):
    mod = _make_fake_lancedb()
    monkeypatch.setitem(sys.modules, "lancedb", mod)
    return mod


@register_encoder("fake_lance_enc")
class _FakeEncoder(Encoder):
    def encode_images(self, images):
        return np.eye(3, dtype="float32")[: len(images)]

    def encode_text(self, texts):
        mapping = {"first": [1, 0, 0], "second": [0, 1, 0], "third": [0, 0, 1]}
        return np.asarray([mapping[t] for t in texts], dtype="float32")


def test_lancedb_is_registered():
    assert INDEXES["lancedb"] is LanceDbIndex


def test_missing_lancedb_raises_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "lancedb", None)
    with pytest.raises(SystemExit, match=r"vidsearch\[lancedb\]"):
        LanceDbIndex()


def test_ephemeral_instances_are_isolated(fake_lancedb):
    a, b = LanceDbIndex(), LanceDbIndex()
    a.add(np.eye(3, dtype="float32")[:1], [{"video": "a.mp4", "t": 0.0}])
    b.add(np.eye(3, dtype="float32")[:1], [{"video": "b.mp4", "t": 0.0}])
    assert a._table.count_rows() == 1
    assert b._table.count_rows() == 1
    assert a._path != b._path


def test_ephemeral_dir_is_cleaned_up(fake_lancedb):
    idx = LanceDbIndex()
    path = idx._path
    del idx
    assert not os.path.isdir(path)


def test_lancedb_add_search_and_edge_cases(fake_lancedb):
    idx = LanceDbIndex()
    assert idx.search(np.array([1.0, 0.0, 0.0], dtype="float32"), k=5) == []

    # Empty add is a no-op
    idx.add(np.empty((0, 3), dtype="float32"), [])
    assert idx.search(np.array([1.0, 0.0, 0.0], dtype="float32"), k=5) == []

    # Mismatched length raises ValueError
    with pytest.raises(ValueError):
        idx.add(np.eye(2, dtype="float32"), [{"video": "x", "t": 0.0}])

    v = np.eye(3, dtype="float32")
    idx.add(v[:2], [{"video": "x", "t": 0.0}, {"video": "x", "t": 1.0}])
    idx.add(v[2:], [{"video": "x", "t": 2.0}])

    hits = idx.search(v[1], k=10)  # k > count must clamp safely
    assert len(hits) == 3
    assert hits[0][1]["t"] == 1.0
    assert hits[0][0] == pytest.approx(1.0)
    assert hits[1][0] == pytest.approx(0.0)
    # metadata rows must not leak the vector column or LanceDB internals
    assert "vector" not in hits[0][1] and "_distance" not in hits[0][1]

    # k <= 0 returns nothing
    assert idx.search(v[0], k=0) == []


def test_lancedb_save_load_and_overwrite(fake_lancedb, tmp_path):
    idx = LanceDbIndex()
    v = np.eye(3, dtype="float32")
    idx.add(v, [{"video": "x", "t": float(i)} for i in range(3)])
    idx.save(tmp_path)

    loaded = LanceDbIndex.load(tmp_path)
    assert loaded.search(v[2], k=1)[0][1]["t"] == 2.0

    # Adding after load keeps the same table and saving to the same path works
    loaded.add(np.array([[0.0, 0.0, 1.0]], dtype="float32"), [{"video": "y", "t": 9.0}])
    loaded.save(tmp_path)
    reloaded = LanceDbIndex.load(tmp_path)
    assert len(reloaded.search(v[2], k=10)) == 4

    # Overwriting with a fresh index replaces previous entries
    fresh = LanceDbIndex()
    fresh.add(v[:1], [{"video": "z", "t": 42.0}])
    fresh.save(tmp_path)
    overwritten = LanceDbIndex.load(tmp_path)
    hits = overwritten.search(v[0], k=5)
    assert len(hits) == 1 and hits[0][1]["t"] == 42.0


def test_lancedb_load_missing_raises(fake_lancedb, tmp_path):
    with pytest.raises(FileNotFoundError):
        LanceDbIndex.load(tmp_path / "does_not_exist")

    # A directory that exists but has no table is also a missing index
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        LanceDbIndex.load(tmp_path / "empty")


def test_vidsearch_end_to_end_with_lancedb(fake_lancedb, tmp_path):
    vs = VidSearch(encoder="fake_lance_enc", index="lancedb")
    vecs = vs.encoder.encode_images([None, None, None])
    metas = [{"video": "/clip.mp4", "t": t} for t in (10.0, 20.0, 30.0)]
    vs.index.add(vecs, metas)
    vs.save(str(tmp_path))

    loaded = VidSearch.load(str(tmp_path))
    res = loaded.search("second", k=1)
    assert res[0]["t"] == 20.0
    assert res[0]["score"] == pytest.approx(1.0)


def test_real_lancedb_roundtrip(tmp_path):
    pytest.importorskip("lancedb")
    v = np.eye(3, dtype="float32")
    idx = LanceDbIndex(path=str(tmp_path / "live"))
    idx.add(v, [{"video": "x", "t": float(i)} for i in range(3)])
    idx.save(str(tmp_path))

    loaded = LanceDbIndex.load(str(tmp_path))
    hits = loaded.search(v[1], k=3)
    assert len(hits) == 3
    assert hits[0][1]["t"] == 1.0
    assert hits[0][0] == pytest.approx(1.0)
