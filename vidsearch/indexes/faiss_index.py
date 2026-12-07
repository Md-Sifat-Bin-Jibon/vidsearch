import json
import os
from typing import Optional

import numpy as np

from ..registry import register_index
from .base import Index


def _import_faiss():
    try:
        import faiss
    except ImportError as e:
        raise SystemExit('faiss index needs faiss: pip install "vidsearch[faiss]"') from e
    return faiss


@register_index("faiss")
class FaissIndex(Index):
    name = "faiss"

    def __init__(self):
        self.faiss = _import_faiss()
        self.index = None
        self.metas = []

    def add(self, vectors, metas):
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if self.index is None:
            self.index = self.faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.metas.extend(metas)

    def search(self, query, k):
        if self.index is None:
            return []
        scores, ids = self.index.search(np.asarray(query, dtype="float32").reshape(1, -1), k)
        return [(float(d), self.metas[i]) for d, i in zip(scores[0], ids[0]) if i >= 0]

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "metas.json"), "w") as f:
            json.dump({"index": self.name, "metas": self.metas}, f)

    @classmethod
    def load(cls, path):
        obj = cls()
        obj.index = obj.faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "metas.json")) as f:
            obj.metas = json.load(f)["metas"]
        return obj


@register_index("faiss-hnsw")
class FaissHnswIndex(FaissIndex):
    """Graph-based approximate index (HNSW) for large libraries. Install: pip install "vidsearch[faiss]"."""

    name = "faiss-hnsw"

    def __init__(self, m: int = 32, ef_construction: int = 40, ef_search: int = 64):
        super().__init__()
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search

    def add(self, vectors, metas):
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if self.index is None:
            self.index = self.faiss.IndexHNSWFlat(vectors.shape[1], self.m, self.faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = self.ef_construction
            self.index.hnsw.efSearch = self.ef_search
        self.index.add(vectors)
        self.metas.extend(metas)

    @classmethod
    def load(cls, path):
        obj = super().load(path)
        obj.index.hnsw.efSearch = obj.ef_search  # search-time setting, kept with the object
        return obj


@register_index("faiss-ivf")
class FaissIvfIndex(FaissIndex):
    """Cluster-based approximate index (IVF) for large libraries. Install: pip install "vidsearch[faiss]"."""

    name = "faiss-ivf"

    _TRAIN_MIN = 4096  # vectors to buffer before training; smaller sets train at the first search/save

    def __init__(self, nlist: Optional[int] = None, nprobe: int = 16):
        super().__init__()
        self.nlist = nlist
        self.nprobe = nprobe
        self._vectors = []  # buffered only until the index is trained
        self._pending = []

    def add(self, vectors, metas):
        if not metas:
            return
        self._vectors.append(np.ascontiguousarray(vectors, dtype="float32"))
        self._pending.extend(metas)
        if self.index is None and sum(len(v) for v in self._vectors) >= self._TRAIN_MIN:
            self._build()
        if self.index is not None:
            self._flush()

    def _build(self):
        """Create and train the IVF index on the vectors buffered so far."""
        vectors = np.vstack(self._vectors)
        nlist = self.nlist or max(1, min(1024, round(4 * len(vectors) ** 0.5)))
        nlist = min(nlist, len(vectors))  # faiss cannot train more centroids than points
        self.index = self.faiss.IndexIVFFlat(
            self.faiss.IndexFlatIP(vectors.shape[1]), vectors.shape[1], nlist, self.faiss.METRIC_INNER_PRODUCT
        )
        if not self.index.is_trained:
            self.index.train(vectors)
        self.index.nprobe = min(self.nprobe, nlist)

    def _flush(self):
        self.index.add(np.vstack(self._vectors))
        self.metas.extend(self._pending)
        self._vectors, self._pending = [], []

    def _ensure_built(self):
        if self.index is None and self._vectors:
            self._build()
        if self.index is not None and self._vectors:
            self._flush()

    def search(self, query, k):
        self._ensure_built()
        return super().search(query, k)

    def save(self, path):
        self._ensure_built()
        return super().save(path)

    @classmethod
    def load(cls, path):
        obj = super().load(path)
        obj.index.nprobe = min(obj.nprobe, obj.index.nlist)  # search-time setting, kept with the object
        return obj
