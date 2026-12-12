"""Speaker diarization (issue #52): tagging, --speaker filtering, all offline."""
import sys
import types

import numpy as np
import pytest

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.diarizers.base import Diarizer, assign_speaker
from vidsearch.diarizers.pyannote import PyannoteDiarizer
from vidsearch.encoders.base import Encoder
from vidsearch.registry import DIARIZERS, register_diarizer, register_encoder, register_transcriber
from vidsearch.transcribers.base import Transcriber
from vidsearch.transcript import TranscriptIndex

# ---- pure overlap helper ----

def test_assign_speaker_picks_largest_overlap():
    turns = [(0.0, 10.0, "SPEAKER_00"), (10.0, 20.0, "SPEAKER_01")]
    assert assign_speaker(turns, 12.0, 14.0) == "SPEAKER_01"   # fully inside one turn
    assert assign_speaker(turns, 8.0, 18.0) == "SPEAKER_01"    # spans both, mostly the second
    assert assign_speaker(turns, 1.0, 3.0) == "SPEAKER_00"     # spans both, mostly the first


def test_assign_speaker_returns_none_without_overlap():
    turns = [(0.0, 10.0, "SPEAKER_00")]
    assert assign_speaker(turns, 12.0, 14.0) is None           # after the turn
    assert assign_speaker(turns, 10.0, 12.0) is None           # merely touching counts as nothing
    assert assign_speaker([], 0.0, 5.0) is None


# ---- transcript storage ----

def test_transcript_adds_speaker_only_when_given():
    ti = TranscriptIndex()
    ti.add("/v.mp4", 0, 2, "hello", speaker="SPEAKER_00")
    ti.add("/v.mp4", 3, 4, "no tag")
    assert ti.segments[0]["speaker"] == "SPEAKER_00"
    assert "speaker" not in ti.segments[1]


def test_transcript_speaker_survives_save_and_load(tmp_path):
    ti = TranscriptIndex()
    ti.add("/v.mp4", 0, 2, "hello", speaker="SPEAKER_01")
    ti.save(str(tmp_path))
    loaded = TranscriptIndex.load(str(tmp_path))
    assert loaded.segments[0]["speaker"] == "SPEAKER_01"


def test_transcript_loads_old_indexes_without_speaker(tmp_path):
    import json
    import os
    with open(os.path.join(str(tmp_path), "transcript.json"), "w") as f:
        json.dump({"segments": [{"video": "/v.mp4", "t": 0.0, "end": 2.0, "text": "old index"}]}, f)
    ti = TranscriptIndex.load(str(tmp_path))
    assert ti.segments[0]["text"] == "old index"
    assert "speaker" not in ti.segments[0]
    assert all("speaker" not in hit for _, hit in ti.search("old index", k=3))


# ---- registry ----

def test_pyannote_diarizer_is_registered():
    assert "pyannote" in DIARIZERS


def test_missing_extra_prints_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)
    with pytest.raises(SystemExit, match=r'pip install "vidsearch\[diarize\]"'):
        PyannoteDiarizer()


# ---- pyannote plugin with a mocked pipeline ----

class _FakeTurn:
    def __init__(self, start, end):
        self.start, self.end = start, end


class _FakeDiarization:
    def __init__(self, turns):
        self.turns = turns

    def itertracks(self, yield_label=False):
        for s, e, label in self.turns:
            yield _FakeTurn(s, e), None, label


class _FakePipeline:
    last_wave = None

    @classmethod
    def from_pretrained(cls, model, **kw):
        inst = cls()
        inst.model = model
        return inst

    def to(self, device):
        return self

    def __call__(self, wave):
        _FakePipeline.last_wave = wave
        return _FakeDiarization([(0.0, 4.0, "SPEAKER_00"), (4.0, 8.0, "SPEAKER_01")])


@pytest.fixture
def fake_pyannote(monkeypatch):
    mod = types.ModuleType("pyannote.audio")
    mod.Pipeline = _FakePipeline
    monkeypatch.setitem(sys.modules, "pyannote.audio", mod)
    monkeypatch.setattr("vidsearch.diarizers.pyannote.load_audio",
                        lambda path, rate=16000: np.zeros(8000, dtype=np.float32))
    _FakePipeline.last_wave = None
    return _FakePipeline


def test_pyannote_turns_feed_waveform_and_yield_labels(fake_pyannote):
    d = PyannoteDiarizer()
    assert list(d.turns("clip.mp4")) == [(0.0, 4.0, "SPEAKER_00"), (4.0, 8.0, "SPEAKER_01")]
    wave = fake_pyannote.last_wave
    assert wave["sample_rate"] == 16000
    assert tuple(wave["waveform"].shape) == (1, 8000)  # mono float32 at 16 kHz


def test_pyannote_skips_videos_without_audio_track(fake_pyannote, monkeypatch):
    monkeypatch.setattr("vidsearch.diarizers.pyannote.load_audio", lambda path, rate=16000: None)
    d = PyannoteDiarizer()
    assert list(d.turns("silent.mp4")) == []
    assert fake_pyannote.last_wave is None  # the gated model is never even invoked


# ---- indexing integration ----

@register_encoder("fake_diar_enc")
class FakeEncoder(Encoder):
    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_transcriber("fake_diar_whisper")
class FakeTranscriber(Transcriber):
    def __init__(self, **_):
        pass

    def segments(self, path):
        yield 2.0, 4.0, "Welcome to the channel"            # inside SPEAKER_00's turn
        yield 30.0, 33.0, "Pricing starts at nine dollars"  # inside SPEAKER_01's turn
        yield 60.0, 62.0, "Thanks for watching"             # outside every turn


@register_diarizer("fake_diar")
class FakeDiarizer(Diarizer):
    def __init__(self, **_):
        pass

    def turns(self, path):
        yield 0.0, 10.0, "SPEAKER_00"
        yield 25.0, 40.0, "SPEAKER_01"


@register_diarizer("broken_diar")
class BrokenDiarizer(Diarizer):
    def __init__(self, **_):
        pass

    def turns(self, path):
        raise RuntimeError("pyannote exploded")
        yield  # pragma: no cover


@register_diarizer("exit_diar")
class ExitDiarizer(Diarizer):
    def __init__(self, **_):
        pass

    def turns(self, path):
        raise SystemExit('Speaker diarization needs pyannote.audio: pip install "vidsearch[diarize]"')
        yield  # pragma: no cover


def _tagged():
    vs = VidSearch(encoder="fake_diar_enc", transcriber="fake_diar_whisper", diarizer="fake_diar")
    vs.index.add(vs.encoder.encode_images([None]), [{"video": "/v.mp4", "t": 31.0}])
    vs._finish_video("/v.mp4", verbose=False)
    return vs


def test_finish_video_tags_segments_with_speakers():
    vs = _tagged()
    by_text = {s["text"]: s.get("speaker") for s in vs.transcript.segments}
    assert by_text["Welcome to the channel"] == "SPEAKER_00"
    assert by_text["Pricing starts at nine dollars"] == "SPEAKER_01"
    assert by_text["Thanks for watching"] is None  # no overlapping turn: left untagged


def test_diarizer_failure_keeps_untagged_segments():
    vs = VidSearch(encoder="fake_diar_enc", transcriber="fake_diar_whisper", diarizer="broken_diar")
    vs._finish_video("/v.mp4", verbose=False)  # must not raise
    assert len(vs.transcript) == 3
    assert all("speaker" not in s for s in vs.transcript.segments)


def test_diarizer_install_hint_reaches_the_user():
    vs = VidSearch(encoder="fake_diar_enc", transcriber="fake_diar_whisper", diarizer="exit_diar")
    with pytest.raises(SystemExit, match=r'pip install "vidsearch\[diarize\]"'):
        vs._finish_video("/v.mp4", verbose=False)


# ---- search side ----

def test_speaker_filter_returns_only_that_speaker_and_json_field():
    vs = _tagged()
    res = vs.search("pricing", k=3, mode="speech", speakers=["SPEAKER_01"])
    assert [r["text"] for r in res] == ["Pricing starts at nine dollars"]
    assert res[0]["speaker"] == "SPEAKER_01"


def test_speaker_filter_accepts_several_labels():
    vs = _tagged()
    res = vs.search("welcome pricing", k=5, mode="speech", speakers=["SPEAKER_00", "SPEAKER_01"])
    assert {r["speaker"] for r in res} == {"SPEAKER_00", "SPEAKER_01"}


def test_speaker_filter_drops_untagged_visual_hits():
    vs = _tagged()
    res = vs.search("welcome", k=5, speakers=["SPEAKER_00"])  # hybrid: visual hit at 31s has no tag
    assert all(r["source"] == "speech" for r in res)
    assert res  # the matching speech segment survived


def test_speaker_filter_rejects_unknown_label():
    vs = _tagged()
    with pytest.raises(SystemExit, match="SPEAKER_09"):
        vs.search("welcome", k=1, speakers=["SPEAKER_09"])


def test_speaker_filter_requires_a_transcript():
    vs = VidSearch(encoder="fake_diar_enc")
    vs.index.add(vs.encoder.encode_images([None]), [{"video": "/v.mp4", "t": 1.0}])
    with pytest.raises(SystemExit, match="no transcript"):
        vs.search("x", k=1, speakers=["SPEAKER_00"])


def test_speaker_filter_requires_a_diarized_index():
    vs = VidSearch(encoder="fake_diar_enc", transcriber="fake_diar_whisper")
    vs._finish_video("/v.mp4", verbose=False)  # transcript exists, but no --diarize
    with pytest.raises(SystemExit, match="no speaker tags"):
        vs.search("welcome", k=1, speakers=["SPEAKER_00"])


# ---- CLI wiring ----

def test_diarize_requires_transcribe():
    with pytest.raises(SystemExit, match="--diarize needs --transcribe"):
        cli.main(["index", "videos/", "--diarize", "-o", "idx"])


def test_diarize_flag_reaches_vidsearch(monkeypatch):
    calls = {}

    class FakeVidSearch:
        def __init__(self, **kw):
            calls.update(kw)

        def add_path(self, path, workers=1, incremental=False, save_to=None, max_download_mb=None):
            pass

        def save(self, path):
            pass

    monkeypatch.setattr(cli, "VidSearch", FakeVidSearch)
    cli.main(["index", "videos/", "--transcribe", "--diarize", "-o", "idx"])
    assert calls["diarizer"] == "pyannote"
    cli.main(["index", "videos/", "--transcribe", "-o", "idx"])
    assert calls["diarizer"] is None


def test_speaker_flag_reaches_search(monkeypatch):
    calls = {}

    class FakeVidSearch:
        def search(self, query, k, mode="auto", **kw):
            calls["speakers"] = kw.get("speakers")
            return []

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: FakeVidSearch()))
    cli.main(["search", "q", "--db", "idx", "--speaker", "SPEAKER_00", "--speaker", "SPEAKER_01"])
    assert calls["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    cli.main(["search", "q", "--db", "idx"])
    assert calls["speakers"] is None


def test_table_output_shows_speaker_label(capsys):
    hit = {"score": 0.9, "video": "/v/a.mp4", "t": 3.0, "time": "0:03", "source": "speech",
           "speaker": "SPEAKER_01", "text": "hello there"}
    cli._print_results([hit], False)
    out = capsys.readouterr().out
    assert "[SPEAKER_01]" in out
    assert "hello there" in out
