"""Keyword index over transcript segments. Pure Python, no extra dependencies."""
import json
import math
import os
import re
import unicodedata
from collections import Counter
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


BM25_K1 = 1.5  # standard Okapi parameters: term-frequency saturation and length normalization
BM25_B = 0.75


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

    def _bm25_scores(self, query_tokens: List[str]) -> List[float]:
        """Okapi BM25 score per segment, normalized to the keyword scorer's 0-1 scale.

        Raw BM25 is unbounded, so scores are divided by a per-query reference: the sum of
        each query term's idf times the best saturation that term achieves anywhere in the
        corpus. The best-matching possible segment therefore scores 1.0. Scaling by a
        single per-query constant preserves the raw BM25 ranking exactly, and the final
        cap keeps hybrid fusion (which expects 0-1 text scores) meaningful. Document
        frequencies and segment lengths are recomputed from the in-memory segments.
        """
        n = len(self.segments)
        counts = [Counter(tokenize(seg["text"])) for seg in self.segments]
        df = Counter()
        for c in counts:
            df.update(c.keys())
        avgdl = (sum(sum(c.values()) for c in counts) / n) if n else 0.0

        def idf(term: str) -> float:
            d = df.get(term, 0)
            return math.log(1.0 + (n - d + 0.5) / (d + 0.5))  # non-negative idf variant

        def norm_of(length: int) -> float:
            return 1.0 - BM25_B + BM25_B * (length / avgdl) if avgdl else 1.0

        best = {}  # best saturation per term: tf*(k1+1)/(tf + k1*norm)
        for count in counts:
            norm = norm_of(sum(count.values()))
            for t in set(query_tokens):
                tf = count.get(t, 0)
                if tf:
                    best[t] = max(best.get(t, 0.0), (tf * (BM25_K1 + 1)) / (tf + BM25_K1 * norm))
        reference = sum(idf(t) * best.get(t, 1.0) for t in query_tokens) or 1.0
        scores = []
        for count in counts:
            norm = norm_of(sum(count.values()))
            raw = 0.0
            for t in query_tokens:
                tf = count.get(t, 0)
                if tf == 0:
                    continue
                raw += idf(t) * (tf * (BM25_K1 + 1)) / (tf + BM25_K1 * norm)
            scores.append(min(raw / reference, 1.0))
        return scores

    def search(self, query: str, k: int, scoring: str = "keyword") -> List[Tuple[float, dict]]:
        """Score = share of query words found in the segment, +0.25 bonus for the exact phrase (max 1.0).

        scoring: "keyword" (default) or "bm25" - Okapi BM25 weights rare terms and short
        segments higher than the share-of-words scorer; both stay on a 0-1 scale.
        """
        if scoring not in ("keyword", "bm25"):
            raise ValueError(f"Unknown scoring '{scoring}'. Use keyword or bm25.")
        q = tokenize(query)
        if not q:
            return []
        phrase = query.lower().strip()
        bm25 = self._bm25_scores(q) if scoring == "bm25" else None
        hits = []
        for i, seg in enumerate(self.segments):
            if bm25 is not None:
                score = bm25[i]
                if score <= 0:
                    continue
            else:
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
