"""Keyword index over transcript segments, with optional per-segment embeddings for
semantic matching (issue #51). Embeddings ride on numpy, already a core dependency."""
import json
import os
import re
import unicodedata
from typing import List, Optional, Tuple

import numpy as np

# Splits on whitespace and punctuation, keeping letters of any script (incl. Bangla combining marks).
_SPLIT = re.compile(r"[\s.,!?;:\"'()\[\]{}<>/\\|`~@#$%^&*+=_\-…।]+")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "on", "and", "or", "it", "this", "that",
    "থেকে",  # Bangla postposition ("from"), stems to junk otherwise
}

# Common, unambiguous Bangla inflectional endings, applied longest first. Only
# words containing Bangla characters are stemmed; English tokens pass through.
# Light stemming intentionally over-stems slightly (আমার -> আমা); that is safe
# here because the query and the segments always go through the same pipeline,
# so both sides of a comparison are normalized identically.
_BANGLA_SUFFIXES = tuple(sorted(
    (
        "গুলিতে", "গুলোতে", "গুলিকে", "গুলোকে",  # plural + locative/dative
        "গুলোর", "গুলির", "গুলো", "গুলি",        # plural (+ genitive)
        "দেরকে", "দের", "েরা", "রা",             # plural
        "থেকে", "েকে", "েতে", "কে", "তে",         # postpositions / case endings
        "েটি", "েটা", "টি", "টা",                 # singular classifiers
        "ের", "য়ে", "ে", "য়", "র",               # genitive, locative vowel, y-insertion
    ),
    key=len,
    reverse=True,
))
_MIN_STEM = 2  # never strip a word below this many characters
_BANGLA_RE = re.compile(r"[\u0980-\u09FF]")


def _bangla_stem(word: str) -> str:
    """Strip up to two stacked inflectional endings (ছেলেদের -> ছেলে -> ছেল)."""
    for _ in range(2):
        for suf in _BANGLA_SUFFIXES:
            if word.endswith(suf) and len(word) - len(suf) >= _MIN_STEM:
                word = word[: len(word) - len(suf)]
                break
        else:
            break
    return word


def _normalize(token: str) -> str:
    """NFC, drop invisible joiners, and light-stem Bangla words so word forms match."""
    token = unicodedata.normalize("NFC", token)
    token = token.replace("\u200c", "").replace("\u200d", "")  # ZWNJ/ZWJ create phantom variants
    if _BANGLA_RE.search(token):
        token = _bangla_stem(token)
    return token


def tokenize(text: str) -> List[str]:
    return [_normalize(t) for t in _SPLIT.split(text.lower()) if t and t not in STOPWORDS]


class TranscriptIndex:
    """Timestamped text (speech or on-screen) searchable by keywords."""

    FILE = "transcript.json"

    def __init__(self, source: str = "speech", file: str = FILE):
        self.source, self.file = source, file
        self.segments: List[dict] = []
        # (N, dim) float32 embeddings aligned with self.segments (row i <-> segments[i]),
        # or None when the index was built without embeddings; searches then fall back
        # to keyword-only, so indexes saved before this feature keep working unchanged.
        self.vecs: Optional[np.ndarray] = None

    def __len__(self):
        return len(self.segments)

    @property
    def vec_file(self) -> str:
        return os.path.splitext(self.file)[0] + "_vecs.npy"

    def extend_vecs(self, vecs) -> None:
        """Append embeddings for the segments just added, keeping row alignment.

        If earlier segments have no embeddings (indexed before this feature), zero
        rows pad the front so row i still belongs to segments[i]; a zero row scores
        0.0 against every query and never surfaces semantically.
        """
        v = np.asarray(vecs, dtype="float32")
        if self.vecs is None and len(self.segments) > len(v):
            pad = np.zeros((len(self.segments) - len(v), v.shape[1]), dtype="float32")
            v = np.vstack([pad, v])
        self.vecs = v if self.vecs is None else np.vstack([self.vecs, v])

    def add(self, video: str, start: float, end: float, text: str) -> None:
        self.segments.append({"video": video, "t": start, "end": end, "text": text})

    def semantic_search(self, qvec, k: int) -> List[Tuple[float, dict]]:
        """Score = cosine between the query embedding and each segment embedding.

        `qvec` must be L2-normalized (the embedder returns normalized rows), so the
        dot product is the cosine; stored rows are normalized the same way.
        """
        if self.vecs is None:
            return []
        scores = self.vecs @ np.asarray(qvec, dtype="float32").reshape(-1)
        top = np.argsort(-scores)[:k]
        return [(float(scores[i]), {**self.segments[i], "source": self.source}) for i in top]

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
        if self.vecs is not None:
            np.save(os.path.join(path, self.vec_file), self.vecs)

    @classmethod
    def load(cls, path: str, source: str = "speech", file: str = FILE) -> "TranscriptIndex":
        obj = cls(source, file)
        fp = os.path.join(path, file)
        if os.path.exists(fp):
            with open(fp, encoding="utf-8") as f:
                obj.segments = json.load(f)["segments"]
        vf = os.path.join(path, obj.vec_file)
        if os.path.exists(vf):
            vecs = np.load(vf)
            if vecs.ndim != 2 or len(vecs) != len(obj.segments):
                raise ValueError(f"{obj.vec_file} does not hold one embedding per segment")
            obj.vecs = vecs.astype("float32")
        return obj
