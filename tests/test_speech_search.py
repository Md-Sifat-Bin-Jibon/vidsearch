import sys

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli, core
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.registry import register_encoder, register_transcriber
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


def test_cli_prints_speech_snippet(tmp_path, capsys):
    _indexed(tmp_path).save(str(tmp_path))
    cli.main(["search", "nine billion", "--db", str(tmp_path), "--mode", "speech", "-k", "1"])
    out = capsys.readouterr().out
    assert "0:30" in out and "nine billion" in out

# ---- semantic (embedding) speech matching, issue #51 ----

class FakeEmbedder:
    """Offline stand-in for SentenceEmbedder with fixed unit vectors, so cosine scores are exact."""

    VEC = {
        "money": [1.0, 0.0],
        "billion pizza": [1.0, 0.0],
        "dollars": [0.8, 0.6],
        "Fortnite made nine billion dollars in two years": [0.6, 0.8],  # cos(money, seg) = 0.6
        "Welcome to the channel": [0.0, 1.0],  # cos(money, seg) = 0.0 -> below the floor
        "Thanks for watching": [-1.0, 0.0],  # cos(money, seg) = -1.0
    }
    DEFAULT = [0.0, -1.0]

    def encode(self, texts):
        v = np.asarray([self.VEC.get(t, self.DEFAULT) for t in texts], dtype="float32")
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


class _TwoFrameExtractor:
    def frames(self, path):
        yield 0.0, Image.new("RGB", (4, 4))
        yield 1.0, Image.new("RGB", (4, 4))


def _semantic_indexed():
    """Like _indexed, but with the transcript embedded (as --semantic indexing does)."""
    vs = VidSearch(encoder="fake_speech_enc", transcriber="fake_whisper")
    metas = [{"video": "/v.mp4", "t": 10.0}, {"video": "/v.mp4", "t": 50.0}]
    vs.index.add(vs.encoder.encode_images([None, None]), metas)
    segs = list(vs.transcriber.segments("/v.mp4"))
    for s, e, t in segs:
        vs.transcript.add("/v.mp4", s, e, t)
    vs.transcript.extend_vecs(FakeEmbedder().encode([t for _, _, t in segs]))
    vs.semantic_model = "fake-model"
    vs.embedder = FakeEmbedder()
    return vs


def test_speech_mode_matches_semantically():
    """'money' shares no word with the dollars segment yet must find it (issue #51)."""
    res = _semantic_indexed().search("money", k=5, mode="speech")
    assert len(res) == 1  # unrelated segments (cos 0.0 / -1.0) never surface
    assert res[0]["t"] == 30.0
    assert res[0]["score"] == pytest.approx(0.6)
    assert res[0]["source"] == "speech"
    assert "billion" in res[0]["text"]


def test_semantic_hit_cannot_replace_a_higher_keyword_score():
    # "billion dollars" scores 1.0 by keyword; its semantic cosine is below the floor.
    res = _semantic_indexed().search("billion dollars", k=5, mode="speech")
    assert res[0]["t"] == 30.0 and res[0]["score"] == 1.0


def test_semantic_score_replaces_a_lower_keyword_score():
    # "billion" alone scores 0.5 by keyword; its semantic cosine of 0.6 wins.
    res = _semantic_indexed().search("billion pizza", k=5, mode="speech")
    assert res[0]["t"] == 30.0 and res[0]["score"] == pytest.approx(0.6)


def test_add_video_embeds_transcript_segments(tmp_path):
    (tmp_path / "v.mp4").write_bytes(b"junk")
    vs = VidSearch(encoder="fake_speech_enc", transcriber="fake_whisper", semantic=True)
    vs.extractor = _TwoFrameExtractor()
    vs.embedder = FakeEmbedder()  # offline: skip the real MiniLM download
    vs.add_video(str(tmp_path / "v.mp4"), verbose=False)
    assert len(vs.transcript.vecs) == len(vs.transcript) == 3
    assert vs.search("money", k=1, mode="speech")[0]["t"] == 30.0


def test_vecs_survive_save_and_load(tmp_path, monkeypatch):
    _semantic_indexed().save(str(tmp_path))
    monkeypatch.setattr(core, "SentenceEmbedder", lambda model: FakeEmbedder())
    loaded = VidSearch.load(str(tmp_path))
    assert loaded.semantic_model == "fake-model"
    res = loaded.search("money", k=1, mode="speech")
    assert res[0]["t"] == 30.0 and res[0]["score"] == pytest.approx(0.6)


def test_index_without_embeddings_stays_keyword_only(tmp_path):
    _indexed(tmp_path).save(str(tmp_path))  # built without --semantic: no vectors
    loaded = VidSearch.load(str(tmp_path))
    assert loaded.transcript.vecs is None
    assert loaded.search("nine billion", k=1, mode="speech")[0]["t"] == 30.0
    assert loaded.search("money", k=3, mode="speech") == []  # no vectors, no false hits


def test_search_without_encoder_still_uses_semantics(tmp_path, monkeypatch):
    # load_encoder=False skips the image/text encoder, but semantic matching is
    # independent of it and must keep working (the embedder is its own model).
    _semantic_indexed().save(str(tmp_path))
    monkeypatch.setattr(core, "SentenceEmbedder", lambda model: FakeEmbedder())
    loaded = VidSearch.load(str(tmp_path), load_encoder=False)
    assert loaded.encoder is None
    assert loaded.search("money", k=1, mode="speech")[0]["t"] == 30.0


def test_info_load_never_creates_the_embedder(tmp_path):
    # Metadata-only loads must not download MiniLM; it is created on first search only.
    _semantic_indexed().save(str(tmp_path))
    loaded = VidSearch.load(str(tmp_path), load_encoder=False)
    assert loaded.semantic_model == "fake-model"
    assert loaded.transcript.vecs is not None
    assert loaded.embedder is None


def test_load_rejects_mismatched_speech_vectors(tmp_path):
    _semantic_indexed().save(str(tmp_path))
    np.save(tmp_path / "transcript_vecs.npy", np.zeros((2, 2), dtype="float32"))
    with pytest.raises(SystemExit):
        VidSearch.load(str(tmp_path))


def test_missing_sentence_transformers_fails_with_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import -> ImportError
    vs = VidSearch(encoder="fake_speech_enc", semantic=True)
    with pytest.raises(SystemExit, match="vidsearch\\[semantic\\]"):
        vs._get_embedder()


def test_extend_vecs_pads_older_segments_without_embeddings():
    ti = TranscriptIndex()
    ti.add("/v.mp4", 0, 1, "old segment one")
    ti.add("/v.mp4", 2, 3, "old segment two")
    ti.add("/v.mp4", 4, 5, "old segment three")
    ti.extend_vecs(np.asarray([[1.0, 0.0]], dtype="float32"))
    assert len(ti.vecs) == len(ti.segments) == 3  # zero rows keep row i aligned with segments[i]
    hits = ti.semantic_search(np.asarray([1.0, 0.0], dtype="float32"), k=3)
    assert hits[0][0] == pytest.approx(1.0) and hits[0][1]["t"] == 4


def test_vec_file_name_follows_the_transcript_file():
    assert TranscriptIndex().vec_file == "transcript_vecs.npy"
    assert TranscriptIndex(source="screen", file="screen_text.json").vec_file == "screen_text_vecs.npy"


def test_cli_prints_semantic_speech_hit(tmp_path, capsys, monkeypatch):
    _semantic_indexed().save(str(tmp_path))
    monkeypatch.setattr(core, "SentenceEmbedder", lambda model: FakeEmbedder())
    cli.main(["search", "money", "--db", str(tmp_path), "--mode", "speech", "-k", "1"])
    out = capsys.readouterr().out
    assert "0:30" in out and "billion" in out
