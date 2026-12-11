import json
import os

import numpy as np

from ..registry import register_index
from .base import Index


@register_index("faiss")
class FaissIndex(Index):
    def __init__(self):
        import faiss

        self.faiss = faiss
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
            json.dump({"index": "faiss", "metas": self.metas}, f)

    @classmethod
    def load(cls, path):
        obj = cls()
        obj.index = obj.faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "metas.json")) as f:
            obj.metas = json.load(f)["metas"]
        return obj

    def videos(self):
        return sorted({m["video"] for m in self.metas})

    def remove_video(self, video):
        keep = [i for i, m in enumerate(self.metas) if m["video"] != video]
        removed = len(self.metas) - len(keep)
        if removed:
            # FlatIP stores raw vectors, so they can be reconstructed and re-added;
            # approximate backends would need a full re-index instead.
            kept_vecs = self.index.reconstruct_n(0, self.index.ntotal)[np.asarray(keep, dtype="int64")]
            dim = kept_vecs.shape[1]
            self.index = self.faiss.IndexFlatIP(dim)
            self.index.add(np.ascontiguousarray(kept_vecs, dtype="float32"))
            self.metas = [self.metas[i] for i in keep]
        return removed
