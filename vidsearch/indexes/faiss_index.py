import json
import os

import numpy as np

from ..registry import register_index
from .base import Index


@register_index("faiss")
class FaissIndex(Index):
    """FAISS inner-product index.

    With `fp16=True` vectors are stored as a float16 scalar-quantized index on
    disk, about half the size of IndexFlatIP; scores stay within float16 rounding.
    """

    def __init__(self, fp16: bool = False):
        import faiss

        self.faiss = faiss
        self.fp16 = fp16
        self.index = None
        self.metas = []

    def add(self, vectors, metas):
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if self.index is None:
            if self.fp16:
                self.index = self.faiss.IndexScalarQuantizer(
                    vectors.shape[1], self.faiss.ScalarQuantizer.QT_fp16, self.faiss.METRIC_INNER_PRODUCT
                )
            else:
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
        obj.index = obj.faiss.read_index(os.path.join(path, "index.faiss"))  # preserves the fp16 quantizer
        obj.fp16 = isinstance(obj.index, obj.faiss.IndexScalarQuantizer)
        with open(os.path.join(path, "metas.json")) as f:
            obj.metas = json.load(f)["metas"]
        return obj
