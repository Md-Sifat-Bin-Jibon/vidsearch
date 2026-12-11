import os
import uuid
from typing import List, Optional, Tuple

import numpy as np

from ..registry import register_index
from .base import Index

_BATCH_SIZE = 4096


@register_index("chroma")
class ChromaIndex(Index):
    """ChromaDB vector index backend using cosine similarity. Install: pip install "vidsearch[chroma]"."""

    def __init__(self, collection_name: str = "vidsearch", path: Optional[str] = None):
        try:
            import chromadb
        except ImportError as e:
            raise SystemExit('Chroma index needs chromadb: pip install "vidsearch[chroma]"') from e

        self._chromadb = chromadb
        self.collection_name = collection_name
        self._path: Optional[str] = os.path.abspath(os.fspath(path)) if path is not None else None
        self._settings = self._make_settings(chromadb)

        if self._path is not None:
            self._client = chromadb.PersistentClient(path=self._path, settings=self._settings)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            self._client = chromadb.EphemeralClient(settings=self._settings)
            # EphemeralClient shares in-memory state per process; isolate each instance.
            ephemeral_name = f"{self.collection_name}_{uuid.uuid4().hex[:8]}"
            self._collection = self._client.get_or_create_collection(
                name=ephemeral_name,
                metadata={"hnsw:space": "cosine"},
            )

        self._next_id = self._collection.count()

    @staticmethod
    def _make_settings(chromadb):
        settings_cls = getattr(getattr(chromadb, "config", None), "Settings", None)
        return settings_cls(anonymized_telemetry=False) if settings_cls is not None else None

    def add(self, vectors: np.ndarray, metas: List[dict]) -> None:
        """Add L2-normalized float32 vectors and their metadata to the Chroma collection."""
        if not metas:
            return
        vecs = np.asarray(vectors, dtype="float32")
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.shape[0] != len(metas):
            raise ValueError(f"vectors ({vecs.shape[0]}) and metas ({len(metas)}) must have the same length")

        n = len(metas)
        for start in range(0, n, _BATCH_SIZE):
            end = min(start + _BATCH_SIZE, n)
            batch_ids = [str(self._next_id + i) for i in range(start, end)]
            self._collection.add(
                ids=batch_ids,
                embeddings=vecs[start:end].tolist(),
                metadatas=[dict(m) for m in metas[start:end]],
            )
        self._next_id += n

    def search(self, query: np.ndarray, k: int) -> List[Tuple[float, dict]]:
        """Return up to `k` (cosine_similarity, metadata) pairs sorted by descending score."""
        count = self._collection.count()
        if count == 0 or k <= 0:
            return []

        n_results = min(k, count)
        q = np.asarray(query, dtype="float32").reshape(-1).tolist()
        res = self._collection.query(
            query_embeddings=[q],
            n_results=n_results,
            include=["metadatas", "distances"],
        )
        metas = res["metadatas"][0] if res.get("metadatas") else []
        dists = res["distances"][0] if res.get("distances") else []
        hits = [(float(1.0 - d), dict(m)) for d, m in zip(dists, metas)]
        hits.sort(key=lambda h: -h[0])
        return hits

    def save(self, path: str) -> None:
        """Persist the Chroma collection to `<path>/chroma`."""
        base_dir = os.fspath(path)
        chroma_dir = os.path.abspath(os.path.join(base_dir, "chroma"))
        os.makedirs(chroma_dir, exist_ok=True)

        if self._path == chroma_dir:
            return

        client = self._chromadb.PersistentClient(path=chroma_dir, settings=self._settings)
        existing = {c.name if hasattr(c, "name") else str(c) for c in client.list_collections()}
        if self.collection_name in existing:
            client.delete_collection(name=self.collection_name)
        target = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        data = self._collection.get(include=["embeddings", "metadatas"])
        ids = data.get("ids") or []
        if ids:
            embeddings = np.asarray(data["embeddings"], dtype="float32").tolist()
            metadatas = [dict(m) for m in data["metadatas"]]
            for start in range(0, len(ids), _BATCH_SIZE):
                end = min(start + _BATCH_SIZE, len(ids))
                target.add(
                    ids=ids[start:end],
                    embeddings=embeddings[start:end],
                    metadatas=metadatas[start:end],
                )

    @classmethod
    def load(cls, path: str) -> "ChromaIndex":
        """Load a persisted Chroma collection from `<path>/chroma`."""
        chroma_dir = os.path.join(os.fspath(path), "chroma")
        if not os.path.isdir(chroma_dir):
            raise FileNotFoundError(f"Chroma index not found at '{chroma_dir}'")
        return cls(path=chroma_dir)

    def videos(self) -> List[str]:
        data = self._collection.get(include=["metadatas"])
        return sorted({m["video"] for m in (data.get("metadatas") or []) if m.get("video")})

    def remove_video(self, video: str) -> int:
        before = self._collection.count()
        if before == 0:
            return 0
        self._collection.delete(where={"video": video})
        return before - self._collection.count()
