"""CLI paths that need no model: option wiring, empty results, --export and `python -m vidsearch`."""
import json
import runpy
import sys

import pytest

from vidsearch import cli, export

HIT = {"score": 0.9, "video": "/v/a.mp4", "t": 3.0, "time": "0:03", "source": "visual"}


class _FakeIndex:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k, **kwargs):
        return self.hits


def _fake_load(monkeypatch, hits):
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex(hits)))


def _run_index(monkeypatch, *extra):
    calls = {}

    class FakeVidSearch:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def add_path(self, path, workers=1, incremental=False, save_to=None, max_download_mb=2000):
            calls["path"] = path
            calls["workers"] = workers

        def save(self, path):
            calls["out"] = path

    monkeypatch.setattr(cli, "VidSearch", FakeVidSearch)
    cli.main(["index", "videos/", "-o", "idx", *extra])
    return calls


def test_index_command_defaults(monkeypatch, capsys):
    calls = _run_index(monkeypatch)
    assert calls["path"] == "videos/"
    assert calls["out"] == "idx"
    assert calls["init"]["encoder"] == "siglip"
    assert calls["init"]["index"] == "numpy"
    assert calls["init"]["transcriber"] is None
    assert calls["init"]["ocr"] is None
    assert "saved index to idx" in capsys.readouterr().out


def test_index_command_passes_options(monkeypatch):
    calls = _run_index(
        monkeypatch,
        "--index", "faiss",
        "--fps", "2",
        "--model", "some-model",
        "--pretrained", "webli",
        "--transcribe",
        "--language", "bn",
        "--ocr",
        "--ocr-langs", "en,bn",
    )
    init = calls["init"]
    assert init["index"] == "faiss"
    assert init["fps"] == 2.0
    assert init["encoder_kw"] == {"model": "some-model", "pretrained": "webli"}
    assert init["transcriber"] == "whisper"
    assert init["transcriber_kw"] == {"model": "base", "language": "bn"}
    assert init["ocr"] == "easyocr"
    assert init["ocr_kw"] == {"languages": ["en", "bn"]}


def test_search_without_matches(monkeypatch, capsys):
    _fake_load(monkeypatch, [])
    cli.main(["search", "anything"])
    assert "No matches found." in capsys.readouterr().out


def test_search_export_writes_clips_and_keeps_json_clean(monkeypatch, capsys):
    _fake_load(monkeypatch, [HIT])
    monkeypatch.setattr(cli, "ensure_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(cli, "export_clips", lambda res, out_dir: [f"{out_dir}/01_a_3s.mp4"])
    cli.main(["search", "anything", "--json", "--export", "clips"])
    captured = capsys.readouterr()
    assert json.loads(captured.out)[0]["video"] == "/v/a.mp4"
    assert "exported clips/01_a_3s.mp4" in captured.err


def test_search_export_fails_fast_without_ffmpeg(monkeypatch):
    def _must_not_load(cls, path):
        raise AssertionError("index must not load when ffmpeg is missing")

    monkeypatch.setattr(export.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(_must_not_load))
    with pytest.raises(SystemExit, match="ffmpeg not found"):
        cli.main(["search", "anything", "--export", "clips"])


def test_python_dash_m_entrypoint(monkeypatch, capsys):
    _fake_load(monkeypatch, [])
    monkeypatch.setattr(sys, "argv", ["vidsearch", "search", "anything"])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("vidsearch", run_name="__main__")
    assert e.value.code == 1  # no matches
    assert "No matches found." in capsys.readouterr().out
