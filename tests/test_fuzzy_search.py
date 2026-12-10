"""Fuzzy matching lets OCR / transcription typos still match (issue #104)."""
from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.transcript import TranscriptIndex, edit_distance


def _index(texts):
    idx = TranscriptIndex(source="screen", file="screen_text.json")
    for i, t in enumerate(texts):
        idx.add(f"/v/clip{i}.mp4", i * 10.0, i * 10.0 + 5.0, t)
    return idx


def test_edit_distance_basics():
    assert edit_distance("fortnite", "fortite") == 1
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "abd") == 1
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("short", "muchlongerword") > 2  # bails out early on the length gap


def test_typo_still_matches_with_fuzzy():
    idx = _index(["Welcome to Fortite season five"])  # OCR misread the game's name
    assert idx.search("fortnite", 5) == []  # without the flag the typo segment is invisible
    hits = idx.search("fortnite", 5, fuzzy=True)
    assert len(hits) == 1
    assert hits[0][0] == 1.0  # the single query word counts as found
    assert "Fortite" in hits[0][1]["text"]


def test_exact_matches_score_the_same_with_fuzzy_on():
    idx = _index(["Fortnite gameplay montage"])
    assert idx.search("fortnite", 5, fuzzy=True)[0][0] == 1.0
    assert idx.search("fortnite", 5)[0][0] == 1.0


def test_unrelated_words_do_not_match_even_fuzzy():
    idx = _index(["a cat sat on the mat"])
    assert idx.search("quantum", 5, fuzzy=True) == []


def test_short_words_are_exempt_from_fuzzy():
    idx = _index(["he was so close to the end"])
    assert idx.search("she", 5, fuzzy=True) == []  # "so" is within distance 1 but far too short


def test_fuzzy_word_outranked_by_full_match():
    idx = _index(["Welcome to Fortite season five", "Fortnite gameplay montage"])
    hits = idx.search("fortnite gameplay", 5, fuzzy=True)
    assert hits[0][1]["video"] == "/v/clip1.mp4"  # both words exact -> 1.0 ranks first
    assert hits[0][0] == 1.0
    assert hits[1][1]["video"] == "/v/clip0.mp4"  # only "fortnite" fuzzy-matched
    assert hits[1][0] == 0.5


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


def test_core_search_passes_fuzzy_through():
    vs = _vs_with_screen(_index(["Welcome to Fortite season five"]))
    assert vs.search("fortnite", 5, mode="text") == []
    hits = vs.search("fortnite", 5, mode="text", fuzzy=True)
    assert len(hits) == 1
    assert hits[0]["text"] == "Welcome to Fortite season five"


def test_cli_forwards_fuzzy_flag(monkeypatch):
    calls = {}

    class _FakeIndex:
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
                   sort="score", top_per_video=None, fuzzy=False):
            calls["fuzzy"] = fuzzy
            return []

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))

    cli.main(["search", "fortnite", "--fuzzy"])
    assert calls["fuzzy"] is True
    cli.main(["search", "fortnite"])
    assert calls["fuzzy"] is False
