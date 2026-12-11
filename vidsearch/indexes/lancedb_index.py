import os
import shutil
import tempfile
import weakref
from typing import List, Optional, Tuple

import numpy as np

from ..registry import register_index
from .base import Index


@register_index("lancedb")
class LanceDbIndex(Index):
    """LanceDB vector index backend using cosine similarity. Install: pip install "vidsearch[lancedb]"."""

    def __init__(self, table_name: str = "vidsearch", path: Optional[str] = None, fp16: bool = False):
        # `fp16` is accepted for backend API parity with numpy/faiss but ignored:
        # LanceDB manages its own on-disk vector encoding.
        try:
            import lancedb
        except ImportError as e:
            raise SystemExit('LanceDB index needs lancedb: pip install "vidsearch[lancedb]"') from e

        self._lancedb = lancedb
        self.table_name = table_name
        self._path: Optional[str] = os.path.abspath(os.fspath(path)) if path is not None else None
        if self._path is None:
            # LanceDB always writes to disk, so ephemeral mode gives each instance its
            # own temp dir (mirrors Chroma's per-process ephemeral collections).
            self._path = tempfile.mkdtemp(prefix="vidsearch-lancedb-")
            weakref.finalize(self, shutil.rmtree, self._path, True)
        self._db = lancedb.connect(self._path)
        self._table = self._open_table()

    def _table_names(self) -> List[str]:
        try:
            return list(self._db.list_tables())  # current lancedb
        except AttributeError:
            return list(self._db.table_names())  # older releases

    def _open_table(self):
        return self._db.open_table(self.table_name) if self.table_name in self._table_names() else None

    def add(self, vectors: np.ndarray, metas: List[dict]) -> None:
        """Add L2-normalized float32 vectors and their metadata rows to the table."""
        if not metas:
            return
        vecs = np.asarray(vectors, dtype="float32")
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.shape[0] != len(metas):
            raise ValueError(f"vectors ({vecs.shape[0]}) and metas ({len(metas)}) must have the same length")
        rows = [dict(m, vector=vecs[i].tolist()) for i, m in enumerate(metas)]
        if self._table is None:
            self._table = self._db.create_table(self.table_name, data=rows)
        else:
            self._table.add(rows)

    def search(self, query: np.ndarray, k: int) -> List[Tuple[float, dict]]:
        """Return up to `k` (cosine_similarity, metadata) pairs sorted by descending score."""
        if self._table is None or k <= 0 or self._table.count_rows() == 0:
            return []
        q = np.asarray(query, dtype="float32").reshape(-1).tolist()
        rows = self._table.search(q).metric("cosine").limit(k).to_list()
        hits = [
            (1.0 - float(r["_distance"]), {c: v for c, v in r.items() if c not in ("vector", "_distance")})
            for r in rows
        ]
        hits.sort(key=lambda h: -h[0])
        return hits

    def save(self, path: str) -> None:
        """Persist the table to `<path>/lancedb`."""
        target = os.path.abspath(os.path.join(os.fspath(path), "lancedb"))
        os.makedirs(target, exist_ok=True)
        if self._path == target:
            return  # persistent instance already lives there
        rows = self._table.to_arrow().to_pylist() if self._table is not None else []
        if not rows:
            return  # nothing indexed yet; faiss/numpy cannot round-trip empty saves either
        self._lancedb.connect(target).create_table(self.table_name, data=rows, mode="overwrite")

    @classmethod
    def load(cls, path: str) -> "LanceDbIndex":
        """Load a persisted table from `<path>/lancedb`."""
        lancedb_dir = os.path.abspath(os.path.join(os.fspath(path), "lancedb"))
        if not os.path.isdir(lancedb_dir):
            raise FileNotFoundError(f"LanceDB index not found at '{lancedb_dir}'")
        obj = cls(path=lancedb_dir)
        if obj._table is None:
            raise FileNotFoundError(f"LanceDB index not found at '{lancedb_dir}'")
        return obj
