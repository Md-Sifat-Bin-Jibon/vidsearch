import json
import os

import numpy as np

from ..registry import register_index
from .base import Index


@register_index("numpy")
class NumpyIndex(Index):
    """Zero-dependency brute-force cosine index. Fine up to ~1M frames."""

    def __init__(self):
        self.vecs = None
        self.metas = []

    def add(self, vectors, metas):
        vectors = np.asarray(vectors, dtype="float32")
        self.vecs = vectors if self.vecs is None else np.vstack([self.vecs, vectors])
        self.metas.extend(metas)

    def search(self, query, k):
        if self.vecs is None:
            return []
        scores = self.vecs @ np.asarray(query, dtype="float32").reshape(-1)
        top = np.argsort(-scores)[:k]
        return [(float(scores[i]), self.metas[i]) for i in top]

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        vectors_path = os.path.normcase(os.path.realpath(os.path.join(path, "vectors.npy")))
        # An unchanged, read-only mapping already on disk must not be truncated by np.save.
        already_saved = (
            isinstance(self.vecs, np.memmap)
            and os.path.exists(vectors_path)
            and os.path.normcase(os.path.realpath(self.vecs.filename)) == vectors_path
        )
        if not already_saved:
            np.save(vectors_path, self.vecs)
        with open(os.path.join(path, "metas.json"), "w") as f:
            json.dump({"index": "numpy", "metas": self.metas}, f)

    @classmethod
    def load(cls, path):
        obj = cls()
        # Memory-map the vectors file so a huge index does not have to fit in RAM:
        # pages are read on demand as queries touch them. Nothing mutates self.vecs
        # in place (add() builds a new array), so read-only mmap is safe.
        obj.vecs = np.load(os.path.join(path, "vectors.npy"), mmap_mode="r")
        with open(os.path.join(path, "metas.json")) as f:
            obj.metas = json.load(f)["metas"]
        return obj
