from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np


class Index(ABC):
    @abstractmethod
    def add(self, vectors: np.ndarray, metas: List[dict]) -> None: ...

    @abstractmethod
    def search(self, query: np.ndarray, k: int) -> List[Tuple[float, dict]]: ...

    @abstractmethod
    def save(self, path: str) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "Index": ...

    # ---- removal (optional backend capability) ----
    # Deliberately NOT abstract: third-party index plugins that were written before
    # this API existed keep working; removal simply raises instead.
    def videos(self) -> List[str]:
        """Distinct video paths stored in this index."""
        raise NotImplementedError("this index backend does not support listing videos")

    def remove_video(self, video: str) -> int:
        """Drop every vector belonging to `video` (exact path match); return how many."""
        raise NotImplementedError("this index backend does not support removal")
