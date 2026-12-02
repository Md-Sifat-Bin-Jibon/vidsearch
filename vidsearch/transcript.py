"""Keyword index over transcript segments. Pure Python, no extra dependencies."""
import json
import os
import re
from typing import List, Tuple

# Splits on whitespace and punctuation, keeping letters of any script (incl. Bangla combining marks).
_SPLIT = re.compile(r"[\s.,!?;:\"'()\[\]{}<>/\\|`~@#$%^&*+=_\-…।]+")
STOPWORDS = {"a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "on", "and", "or", "it", "this", "that"}


def tokenize(text: str) -> List[str]:
    return [t for t in _SPLIT.split(text.lower()) if t and t not in STOPWORDS]


class TranscriptIndex:
    """Timestamped text (speech or on-screen) searchable by keywords."""

    FILE = "transcript.json"

    def __init__(self, source: str = "speech", file: str = FILE):
        self.source, self.file = source, file
        self.segments: List[dict] = []

    def __len__(self):
        return len(self.segments)

    def add(self, video: str, start: float, end: float, text: str) -> None:
        self.segments.append({"video": video, "t": start, "end": end, "text": text})

    def search(self, query: str, k: int) -> List[Tuple[float, dict]]:
        """Score = share of query words found in the segment, +0.25 bonus for the exact phrase (max 1.0)."""
        q = tokenize(query)
        if not q:
            return []
        phrase = query.lower().strip()
        hits = []
        for seg in self.segments:
            words = set(tokenize(seg["text"]))
            score = sum(1 for t in q if t in words) / len(q)
            if score == 0:
                continue
            if phrase and phrase in seg["text"].lower():
                score += 0.25
            hits.append((min(score, 1.0), {**seg, "source": self.source}))
        hits.sort(key=lambda h: -h[0])
        return hits[:k]

    def save(self, path: str) -> None:
        with open(os.path.join(path, self.file), "w", encoding="utf-8") as f:
            json.dump({"segments": self.segments}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str, source: str = "speech", file: str = FILE) -> "TranscriptIndex":
        obj = cls(source, file)
        fp = os.path.join(path, file)
        if os.path.exists(fp):
            with open(fp, encoding="utf-8") as f:
                obj.segments = json.load(f)["segments"]
        return obj
