"""BM25 as an alternative ranking for speech / on-screen text (issue #103)."""
import pytest

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.transcript import TranscriptIndex


def _index(texts):
    idx = TranscriptIndex(source="screen", file="screen_text.json")
    for i, t in enumerate(texts):
        idx.add(f"/v/clip{i}.mp4", i * 10.0, i * 10.0 + 5.0, t)
    return idx


def test_bm25_full_match_scores_one():
    idx = _index(["crash market footage"])  # words present, but not as the exact phrase
    hits = idx.search("market crash", 5, scoring="bm25")
    assert len(hits) == 1
    assert hits[0][0] == pytest.approx(1.0)  # one occurrence of every term at average length


def test_bm25_separates_what_keyword_ties():
    corpus = [
        "market crash",                                                        # short and precise
        "market market market market update crash report today tonight now",   # repetitive and long
    ]
    idx = _index(corpus)
    keyword = idx.search("market crash", 5)  # share of words: both segments score 1.0
    assert keyword[0][0] == 1.0 and keyword[1][0] == 1.0

    ranked = idx.search("market crash", 5, scoring="bm25")
    assert ranked[0][1]["text"] == "market crash"  # the precise segment ranks first
    assert ranked[0][0] > ranked[1][0]             # ...strictly, not by insertion order
    assert 0.0 < ranked[1][0] < 1.0                # length normalization penalizes the long one


def test_bm25_weights_rare_terms_above_common_ones():
    idx = _index(["crash", "market", "market update"])
    assert [h[0] for h in idx.search("crash market", 5)] == [0.5, 0.5, 0.5]  # keyword ties all three

    ranked = idx.search("crash market", 5, scoring="bm25")
    assert [h[1]["text"] for h in ranked] == ["crash", "market", "market update"]
    assert ranked[0][0] > ranked[1][0] > ranked[2][0]  # rare "crash" beats "market", long doc last


def test_bm25_unknown_scoring_raises():
    with pytest.raises(ValueError):
        TranscriptIndex().search("query", 5, scoring="tfidf")
    vs = VidSearch.__new__(VidSearch)
    with pytest.raises(ValueError):
        vs.search("query", scoring="nope")


def test_bm25_on_empty_index_returns_nothing():
    assert TranscriptIndex().search("market crash", 5, scoring="bm25") == []


def test_keyword_scoring_is_unchanged_by_the_option():
    idx = _index(["market crash footage", "market update"])
    assert [h[1]["text"] for h in idx.search("market crash", 5)] == ["market crash footage", "market update"]
    assert [h[0] for h in idx.search("market crash", 5)] == [1.0, 0.5]
    assert [h[0] for h in idx.search("market crash", 5, scoring="keyword")] == [1.0, 0.5]


def _vs_with_screen(screen_text) -> VidSearch:
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = None
    vs.extractor = None
    vs.batch_size = 32
    vs.index = None
    vs.transcriber = None
    vs.transcript = TranscriptIndex()
    vs.ocr = None
    vs.ocr_every = 2.0
    vs.screen_text = screen_text
    return vs


def test_core_search_passes_scoring_through():
    vs = _vs_with_screen(_index(["market crash footage", "market market market update"]))
    hits = vs.search("market crash", 5, mode="text")
    assert hits[0]["text"] == "market crash footage"  # keyword: full match wins

    ranked = vs.search("market crash", 5, mode="text", scoring="bm25")
    assert ranked[0]["text"] == "market crash footage"  # bm25 agrees here...
    assert all(0.0 <= h["score"] <= 1.0 for h in ranked)  # ...but on the same 0-1 scale


def test_cli_forwards_scoring_flag(monkeypatch):
    calls = {}

    class _FakeIndex:
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
                   sort="score", scoring="keyword"):
            calls["scoring"] = scoring
            return []

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))

    cli.main(["search", "market crash", "--scoring", "bm25"])
    assert calls["scoring"] == "bm25"
    cli.main(["search", "market crash"])
    assert calls["scoring"] == "keyword"
