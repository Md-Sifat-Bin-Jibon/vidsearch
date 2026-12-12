from abc import ABC, abstractmethod
from typing import Iterator, Optional, Tuple


class Diarizer(ABC):
    """Finds who is speaking in a video's audio track, as timestamped turns."""

    @abstractmethod
    def turns(self, path: str) -> Iterator[Tuple[float, float, str]]:
        """Yield (start_seconds, end_seconds, speaker_label) for every speech turn."""


def assign_speaker(turns, start: float, end: float) -> Optional[str]:
    """The label of the turn overlapping [start, end] most; None when they never touch.

    A transcript segment that spans several turns is tagged with the speaker that
    holds the largest share of it. Turns are (start, end, label) tuples.
    """
    best, best_overlap = None, 0.0
    for t_start, t_end, label in turns:
        overlap = min(end, t_end) - max(start, t_start)
        if overlap > best_overlap:
            best, best_overlap = label, overlap
    return best
