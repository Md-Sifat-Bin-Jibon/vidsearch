import json
import os

import numpy as np

from ..registry import register_index
from .base import Index


@register_index("numpy")
class NumpyIndex(Index):
    """Zero-dependency brute-force cosine index. Fine up to ~1M frames.

    With `fp16=True`, `save()` stores vectors as float16 on disk (about half the
    file size); `load()` casts them back to float32, so in RAM and at search time
    everything is float32 either way.
    """

    def __init__(self, fp16: bool = False):
        self.vecs = None
        self.metas = []
        self.fp16 = fp16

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
        vecs = self.vecs.astype("float16") if self.fp16 and self.vecs is not None else self.vecs
        np.save(os.path.join(path, "vectors.npy"), vecs)
        with open(os.path.join(path, "metas.json"), "w") as f:
            json.dump({"index": "numpy", "metas": self.metas}, f)

    @classmethod
    def load(cls, path):
        obj = cls()
        # Memory-map the vectors file so a huge index does not have to fit in RAM:
        # pages are read on demand as queries touch them. Nothing mutates self.vecs
        # in place (add() builds a new array), so read-only mmap is safe.
        vecs = np.load(os.path.join(path, "vectors.npy"), mmap_mode="r")
        if vecs.dtype == np.float16:  # written by save(fp16=True): cast back to float32
            vecs = vecs.astype("float32")
            obj.fp16 = True
        obj.vecs = vecs
        with open(os.path.join(path, "metas.json")) as f:
            obj.metas = json.load(f)["metas"]
        return obj
