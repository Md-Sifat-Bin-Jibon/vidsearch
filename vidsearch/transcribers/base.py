from abc import ABC, abstractmethod
from typing import Iterator, Tuple


class Transcriber(ABC):
    """Turns a video's audio track into timestamped text segments."""

    @abstractmethod
    def segments(self, path: str) -> Iterator[Tuple[float, float, str]]:
        """Yield (start_seconds, end_seconds, text)."""
