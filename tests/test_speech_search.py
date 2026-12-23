import numpy as np
import pytest

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.registry import ENCODERS, register_encoder, register_transcriber
from vidsearch.transcribers.base import Transcriber
from vidsearch.transcript import TranscriptIndex, tokenize


@register_encoder("fake_speech_enc")
class FakeEncoder(Encoder):
    """Offline stand-in: everything maps to the same unit vector (visual scores all equal)."""

    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_transcriber("fake_whisper")
class FakeTranscriber(Transcriber):
    def __init__(self, **_):
        pass

    def segments(self, path):
        yield 2.0, 4.0, "Welcome to the channel"
        yield 30.0, 33.0, "Fortnite made nine billion dollars in two years"
        yield 60.0, 62.0, "Thanks for watching"


def test_tokenize_handles_punctuation_and_bangla():
    assert tokenize("Hello, World!") == ["hello", "world"]
    assert tokenize("আমি ভাত খাই।") == ["আমি", "ভাত", "খাই"]


def test_transcript_search_ranks_best_segment_first():
    ti = TranscriptIndex()
    ti.add("/v.mp4", 1, 2, "cats are great")
    ti.add("/v.mp4", 5, 6, "nine billion dollars")
    hits = ti.search("billion dollars", k=5)
    assert hits[0][1]["t"] == 5 and hits[0][0] == 1.0
    assert ti.search("zebra", k=5) == []


def _indexed(tmp_path):
    vs = VidSearch(encoder="fake_speech_enc", transcriber="fake_whisper")
    metas = [{"video": "/v.mp4", "t": 10.0}, {"video": "/v.mp4", "t": 50.0}]
    vs.index.add(vs.encoder.encode_images([None, None]), metas)
    for s, e, t in vs.transcriber.segments("/v.mp4"):
        vs.transcript.add("/v.mp4", s, e, t)
    return vs


def test_speech_mode_returns_text_and_source(tmp_path):
    res = _indexed(tmp_path).search("nine billion", k=1, mode="speech")
    assert res[0]["t"] == 30.0
    assert res[0]["source"] == "speech"
    assert "billion" in res[0]["text"]


def test_hybrid_puts_exact_speech_match_above_visual(tmp_path):
    res = _indexed(tmp_path).search("billion dollars", k=3, mode="hybrid")
    assert res[0]["source"] == "speech"
    assert {r["source"] for r in res} == {"speech", "visual"}


def test_auto_mode_is_visual_without_transcript():
    vs = VidSearch(encoder="fake_speech_enc")
    vs.index.add(vs.encoder.encode_images([None]), [{"video": "/v.mp4", "t": 1.0}])
    assert vs.search("anything", k=1)[0]["source"] == "visual"
    with pytest.raises(SystemExit):
        vs.search("anything", k=1, mode="speech")


def test_transcript_survives_save_and_load(tmp_path):
    vs = _indexed(tmp_path)
    vs.save(str(tmp_path))
    loaded = VidSearch.load(str(tmp_path))
    assert len(loaded.transcript) == 3
    assert loaded.search("thanks watching", k=1, mode="speech")[0]["t"] == 60.0


def test_cli_prints_speech_snippet(tmp_path, capsys, monkeypatch):
    _indexed(tmp_path).save(str(tmp_path))
    monkeypatch.setitem(ENCODERS, "fake_speech_enc", lambda: pytest.fail("speech search loaded the encoder"))
    cli.main(["search", "nine billion", "--db", str(tmp_path), "--mode", "speech", "-k", "1"])
    out = capsys.readouterr().out
    assert "0:30" in out and "nine billion" in out


def test_loaded_index_initializes_visual_encoder_once(tmp_path, monkeypatch):
    _indexed(tmp_path).save(str(tmp_path))
    instances = []

    def create():
        encoder = FakeEncoder()
        instances.append(encoder)
        return encoder

    monkeypatch.setitem(ENCODERS, "fake_speech_enc", create)
    loaded = VidSearch.load(str(tmp_path))
    assert not instances
    assert {r["source"] for r in loaded.search("billion")} == {"speech", "visual"}
    assert loaded.search("anything", mode="visual")[0]["source"] == "visual"
    assert instances == [loaded.encoder]
