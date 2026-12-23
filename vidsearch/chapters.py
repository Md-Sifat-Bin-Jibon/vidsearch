"""Optional container chapters, stored once per video in the JSON manifest."""
import math
from typing import Iterator, List, Tuple


def read_chapters(path: str) -> List[dict]:
    """Read chapter times in seconds while the local media file is still available."""
    try:
        import av

        with av.open(path) as container:
            chapters = container.chapters()
    except (ImportError, AttributeError, OSError, ValueError):
        # Older PyAV versions lack chapters(), and some containers cannot be probed.
        return []

    return [
        {
            "start": float(c["start"] * c["time_base"]),  # type: ignore[operator]  # guarded below
            "end": float(c["end"] * c["time_base"]),  # type: ignore[operator]
            "title": c["metadata"].get("title", ""),
        }
        for c in chapters
    ]


def video_chapters(record: dict) -> Iterator[Tuple[float, float, str]]:
    """Ignore malformed optional metadata and keep terminal output on a single line."""
    chapters = record.get("chapters") if isinstance(record, dict) else None
    if not isinstance(chapters, list):
        return
    for number, chapter in enumerate(chapters, 1):
        try:
            start, end = float(chapter["start"]), float(chapter["end"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not (0 <= start < end and math.isfinite(end)):
            continue
        title = chapter.get("title")
        text = "".join(c if c.isprintable() else " " for c in title).strip() if isinstance(title, str) else ""
        yield start, end, text or f"Chapter {number}"
