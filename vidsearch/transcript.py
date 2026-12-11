"""Keyword index over transcript segments. Pure Python, no extra dependencies."""
import json
import os
import re
import unicodedata
from typing import List, Tuple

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


def edit_distance(a: str, b: str, limit: int = 2) -> int:
    """Levenshtein distance between `a` and `b`, bailing out with `limit + 1` once they are too far apart."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur, row_min = [i], i
        for j, cb in enumerate(b, 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            cur.append(v)
            row_min = min(row_min, v)
        if row_min > limit:  # whole row above the limit: the words can never come closer again
            return limit + 1
        prev = cur
    return prev[-1]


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

    def _fuzzy_hit(self, word: str, words: set, limit: int = 2) -> bool:
        """True when some segment word is within `limit` edits of `word`.

        Words shorter than 4 characters are exempt: for them an edit distance of 1-2
        is usually a different word, not a typo ("to" vs "so", "he" vs "she").
        """
        if len(word) < 4:
            return False
        return any(
            edit_distance(word, w, limit) <= limit
            for w in words if abs(len(w) - len(word)) <= limit
        )

    def search(self, query: str, k: int, fuzzy: bool = False) -> List[Tuple[float, dict]]:
        """Score = share of query words found in the segment, +0.25 bonus for the exact phrase (max 1.0).

        With `fuzzy=True`, a query word with no exact match still counts when a segment word
        is within an edit distance of 2, so OCR or transcription typos ("Fortite") still
        match the intended word ("Fortnite").
        """
        q = tokenize(query)
        if not q:
            return []
        phrase = query.lower().strip()
        hits = []
        for seg in self.segments:
            words = set(tokenize(seg["text"]))
            matched = sum(1 for t in q if t in words or (fuzzy and self._fuzzy_hit(t, words)))
            score = matched / len(q)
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
