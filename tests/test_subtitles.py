"""Speech indexing from existing local subtitles, without video codecs or model downloads."""
from types import SimpleNamespace

import numpy as np
import pytest

from vidsearch import VidSearch, cli
from vidsearch.registry import ENCODERS, EXTRACTORS, TRANSCRIBERS

SRT = "\ufeff1\r\n00:00:01,250 --> 00:00:03,500\r\nHello\r\n世界\r\n\r\n2\r\n01:02:03,004 --> 01:02:05,000\r\nend"
VTT = """WEBVTT

NOTE don't index this block
00:00.000 --> 00:01.000
ignore

caption-id
00:02.100 --> 00:04.500 align:start position:5%
<b>বাংলা</b> &amp; English
"""


@pytest.fixture
def index_video(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    encoder = SimpleNamespace(encode_images=lambda images: np.ones((len(images), 1), dtype="float32"))
    extractor = SimpleNamespace(frames=lambda video: [(0.0, None)])
    monkeypatch.setitem(ENCODERS, "siglip", lambda **kw: encoder)
    monkeypatch.setitem(EXTRACTORS, "fixed_fps", lambda **kw: extractor)
    (tmp_path / "lecture.mp4").touch()

    def run(*flags):
        cli.main(["index", "lecture.mp4", "-o", "db", *flags])
        return VidSearch.load("db", load_encoder=False)

    return run


def test_srt_round_trip_and_opt_out(index_video, tmp_path, capsys):
    (tmp_path / "lecture.srt").write_bytes(SRT.encode())
    (tmp_path / "lecture.vtt").write_text(VTT, encoding="utf-8")
    vs = index_video()
    assert [(s["t"], s["end"], s["text"]) for s in vs.transcript.segments] == [
        (1.25, 3.5, "Hello 世界"), (3723.004, 3725.0, "end"),
    ]
    hit, = vs.search("世界", mode="speech")
    assert (hit["t"], hit["source"]) == (1.25, "speech")
    cli.main(["info", "--db", "db"])
    assert "SRT" in capsys.readouterr().out
    assert not index_video("--subtitles", "off").transcript


def test_webvtt_cue_id_settings_and_comments(index_video, tmp_path, capsys):
    (tmp_path / "lecture.vtt").write_text(VTT, encoding="utf-8")
    vs = index_video("--subtitles", "auto")
    cue, = vs.transcript.segments
    assert (cue["t"], cue["end"], cue["text"]) == (2.1, 4.5, "বাংলা & English")
    cli.main(["info", "--db", "db"])
    assert "WebVTT" in capsys.readouterr().out


@pytest.mark.parametrize("subtitles", ["auto", "off"])
def test_explicit_whisper_wins(index_video, monkeypatch, tmp_path, capsys, subtitles):
    (tmp_path / "lecture.srt").write_text(SRT, encoding="utf-8")
    monkeypatch.setitem(TRANSCRIBERS, "whisper", lambda **kw: SimpleNamespace(
        speech_source="Whisper", segments=lambda path: [(2.0, 3.0, "from audio")],
    ))
    vs = index_video("--transcribe", "--subtitles", subtitles)
    assert [s["text"] for s in vs.transcript.segments] == ["from audio"]
    cli.main(["info", "--db", "db"])
    assert "Whisper" in capsys.readouterr().out


def test_missing_and_unreadable_sidecar_keep_video(index_video, tmp_path):
    assert not index_video().transcript
    (tmp_path / "lecture.srt").write_bytes(b"\xff")
    vs = index_video()
    assert not vs.transcript
    assert len(vs.index.metas) == 1


def test_invalid_cue_does_not_hide_the_next_cue(index_video, tmp_path):
    (tmp_path / "lecture.vtt").write_text(
        "WEBVTT\n\nbad timestamp --> 00:01.000\nmalformed\n\n"
        "00:05.000 --> 00:04.000\nbackwards\n\n"
        "00:06.000 --> 00:07.000\n<v Alice>valid cue</v>\n", encoding="utf-8",
    )
    vs = index_video()
    assert [s["text"] for s in vs.transcript.segments] == ["valid cue"]
