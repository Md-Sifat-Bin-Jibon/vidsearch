"""Bangla normalization in tokenize(): NFC, ZWNJ removal, light suffix stripping (issue #105)."""
import unicodedata

from vidsearch.transcript import TranscriptIndex, tokenize


def test_genitive_matches_citation_form():
    assert tokenize("সোনার বাংলা") == tokenize("সোনা বাংলা")


def test_query_finds_inflected_segment():
    idx = TranscriptIndex()
    idx.add("v.mp4", 0.0, 2.0, "আমার সোনার বাংলা")
    hits = idx.search("সোনা", k=3)
    assert hits and hits[0][1]["text"] == "আমার সোনার বাংলা"
    assert hits[0][0] == 1.0


def test_plural_and_classifiers_reduce():
    assert tokenize("বইগুলো") == tokenize("বই") == ["বই"]
    assert tokenize("বইগুলি পড়া") == tokenize("বই পড়া")
    assert tokenize("বইটি") == tokenize("বইটা") == ["বই"]


def test_locative_and_dative():
    assert tokenize("ঘরে") == ["ঘর"]
    assert tokenize("রামকে দেখা") == tokenize("রাম দেখা")


def test_stacked_endings_need_two_passes():
    assert tokenize("ছেলেদের") == tokenize("ছেল")  # দের -> ছেলে, then ে -> ছেল
    assert tokenize("মায়ের") == ["মা"]             # ের -> মায়, then য় -> মা


def test_y_insertion_cleanup():
    assert tokenize("বইয়ে") == ["বই"]


def test_nfc_and_joiner_variants_unify():
    nfd = unicodedata.normalize("NFD", "বাংলা")
    assert tokenize(nfd) == tokenize("বাংলা")
    assert tokenize("ক\u200dরি") == tokenize("করি")  # ZWJ
    assert tokenize("ক\u200cরি") == tokenize("করি")  # ZWNJ


def test_english_tokens_untouched():
    assert tokenize("Reading books") == ["reading", "books"]
    assert tokenize("The teacher said") == ["teacher", "said"]


def test_short_words_protected():
    assert tokenize("সে") == ["সে"]  # min-stem guard keeps 2-char words whole


def test_postposition_stopword():
    assert tokenize("বাড়ি থেকে") == ["বাড়ি"]  # থেকে acts like a function word


def test_stored_text_stays_original():
    idx = TranscriptIndex()
    idx.add("v.mp4", 0.0, 1.0, "সোনার বাংলা")
    assert idx.segments[0]["text"] == "সোনার বাংলা"  # display text is never rewritten
