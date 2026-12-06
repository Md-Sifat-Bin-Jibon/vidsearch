import json
import os
import sys
import types

import numpy as np
import pytest

from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.indexes.chroma_index import ChromaIndex
from vidsearch.registry import INDEXES, register_encoder


class _FakeCollection:
    """In-memory / JSON-backed stand-in for a ChromaDB cosine collection."""

    def __init__(self, name, metadata=None, store_path=None):
        self.name = name
        self.metadata = metadata or {}
        self._store_path = store_path
        self._ids = []
        self._embeddings = []
        self._metadatas = []
        if store_path and os.path.isfile(store_path):
            with open(store_path) as f:
                data = json.load(f)
            self._ids = data["ids"]
            self._embeddings = data["embeddings"]
            self._metadatas = data["metadatas"]

    def _flush(self):
        if not self._store_path:
            return
        os.makedirs(os.path.dirname(self._store_path), exist_ok=True)
        with open(self._store_path, "w") as f:
            json.dump(
                {"ids": self._ids, "embeddings": self._embeddings, "metadatas": self._metadatas},
                f,
            )

    def count(self):
        return len(self._ids)

    def add(self, ids, embeddings, metadatas):
        if len(ids) != len(set(ids)) or set(ids) & set(self._ids):
            raise ValueError("Duplicate IDs")
        self._ids.extend(ids)
        self._embeddings.extend(embeddings)
        self._metadatas.extend(metadatas)
        self._flush()

    def get(self, include=None):
        return {
            "ids": list(self._ids),
            "embeddings": np.asarray(self._embeddings, dtype="float32") if self._embeddings else [],
            "metadatas": list(self._metadatas),
        }

    def query(self, query_embeddings, n_results, include=None):
        if n_results > len(self._ids):
            raise ValueError("n_results exceeds collection count")
        q = np.asarray(query_embeddings[0], dtype="float32")
        q_norm = q / (np.linalg.norm(q) or 1.0)
        vecs = np.asarray(self._embeddings, dtype="float32")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        cos_sim = (vecs / norms) @ q_norm
        dists = 1.0 - cos_sim
        order = np.argsort(dists)[:n_results]
        return {
            "ids": [[self._ids[i] for i in order]],
            "distances": [[float(dists[i]) for i in order]],
            "metadatas": [[dict(self._metadatas[i]) for i in order]],
        }


def _make_fake_chromadb():
    """Build a lightweight fake `chromadb` module that supports ephemeral and persistent clients."""
    ephemeral_store = {}
    recorded_settings = []

    class Settings:
        def __init__(self, anonymized_telemetry=True):
            self.anonymized_telemetry = anonymized_telemetry

    class EphemeralClient:
        def __init__(self, settings=None):
            recorded_settings.append(settings)

        def get_or_create_collection(self, name, metadata=None):
            if name not in ephemeral_store:
                ephemeral_store[name] = _FakeCollection(name, metadata=metadata)
            return ephemeral_store[name]

        def list_collections(self):
            return list(ephemeral_store.values())

        def delete_collection(self, name):
            ephemeral_store.pop(name, None)

    class PersistentClient:
        def __init__(self, path, settings=None):
            recorded_settings.append(settings)
            self._path = os.fspath(path)
            os.makedirs(self._path, exist_ok=True)

        def _file(self, name):
            return os.path.join(self._path, f"{name}.json")

        def get_or_create_collection(self, name, metadata=None):
            col = _FakeCollection(name, metadata=metadata, store_path=self._file(name))
            col._flush()
            return col

        def list_collections(self):
            names = [os.path.splitext(f)[0] for f in os.listdir(self._path) if f.endswith(".json")]
            return [types.SimpleNamespace(name=n) for n in names]

        def delete_collection(self, name):
            fp = self._file(name)
            if os.path.isfile(fp):
                os.remove(fp)

    mod = types.ModuleType("chromadb")
    mod.EphemeralClient = EphemeralClient
    mod.PersistentClient = PersistentClient
    mod.config = types.SimpleNamespace(Settings=Settings)
    mod._recorded_settings = recorded_settings
    return mod


@pytest.fixture
def fake_chromadb(monkeypatch):
    mod = _make_fake_chromadb()
    monkeypatch.setitem(sys.modules, "chromadb", mod)
    return mod


@register_encoder("fake_chroma_enc")
class _FakeEncoder(Encoder):
    def encode_images(self, images):
        return np.eye(3, dtype="float32")[: len(images)]

    def encode_text(self, texts):
        mapping = {"first": [1, 0, 0], "second": [0, 1, 0], "third": [0, 0, 1]}
        return np.asarray([mapping[t] for t in texts], dtype="float32")


def test_chroma_is_registered():
    assert INDEXES["chroma"] is ChromaIndex


def test_missing_chromadb_raises_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", None)
    with pytest.raises(SystemExit, match=r"vidsearch\[chroma\]"):
        ChromaIndex()


def test_chroma_disables_telemetry(fake_chromadb):
    ChromaIndex()
    assert fake_chromadb._recorded_settings[-1].anonymized_telemetry is False


def test_chroma_add_search_and_edge_cases(fake_chromadb):
    idx = ChromaIndex()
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


def test_chroma_save_load_and_overwrite(fake_chromadb, tmp_path):
    idx = ChromaIndex()
    v = np.eye(3, dtype="float32")
    idx.add(v, [{"video": "x", "t": float(i)} for i in range(3)])
    idx.save(tmp_path)

    loaded = ChromaIndex.load(tmp_path)
    assert loaded.search(v[2], k=1)[0][1]["t"] == 2.0

    # Adding after load uses non-colliding IDs and saving to the same path works
    loaded.add(np.array([[0.0, 0.0, 1.0]], dtype="float32"), [{"video": "y", "t": 9.0}])
    loaded.save(tmp_path)
    reloaded = ChromaIndex.load(tmp_path)
    assert len(reloaded.search(v[2], k=10)) == 4

    # Overwriting with a fresh index replaces previous entries
    fresh = ChromaIndex()
    fresh.add(v[:1], [{"video": "z", "t": 42.0}])
    fresh.save(tmp_path)
    overwritten = ChromaIndex.load(tmp_path)
    hits = overwritten.search(v[0], k=5)
    assert len(hits) == 1 and hits[0][1]["t"] == 42.0


def test_chroma_load_missing_raises(fake_chromadb, tmp_path):
    with pytest.raises(FileNotFoundError):
        ChromaIndex.load(tmp_path / "does_not_exist")


def test_vidsearch_end_to_end_with_chroma(fake_chromadb, tmp_path):
    vs = VidSearch(encoder="fake_chroma_enc", index="chroma")
    vecs = vs.encoder.encode_images([None, None, None])
    metas = [{"video": "/clip.mp4", "t": t} for t in (10.0, 20.0, 30.0)]
    vs.index.add(vecs, metas)
    vs.save(str(tmp_path))

    loaded = VidSearch.load(str(tmp_path))
    res = loaded.search("second", k=1)
    assert res[0]["t"] == 20.0
    assert res[0]["score"] == pytest.approx(1.0)
