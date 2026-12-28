"""CLI paths that need no model: option wiring, empty results, --export and `python -m vidsearch`."""
import json
import runpy
import sys

import pytest

from vidsearch import cli, export, report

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
    assert calls["init"]["transcriber"] == "subtitles"
    assert _run_index(monkeypatch, "--subtitles", "off")["init"]["transcriber"] is None
    assert calls["init"]["ocr"] is None
    assert "saved index to idx" in capsys.readouterr().err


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


def test_search_json_thumbs_wiring(monkeypatch, tmp_path, capsys):
    missing_hit = {"score": 0.5, "video": "/v/missing.mp4", "t": 9.0, "time": "0:09", "source": "visual"}
    hits = [dict(HIT), dict(missing_hit)]
    expected = [dict(h) for h in hits]
    calls = []

    def _fake_thumb(video, t, **kwargs):
        calls.append((video, t, kwargs))
        return "data:image/jpeg;base64,ok" if video == HIT["video"] else None

    _fake_load(monkeypatch, hits)
    monkeypatch.setattr(report, "extract_thumbnail", _fake_thumb)

    cli.main(["search", "anything", "--json"])
    assert json.loads(capsys.readouterr().out) == expected
    assert calls == []

    cli.main(["search", "anything"])
    plain = capsys.readouterr()
    cli.main(["search", "anything", "--json-thumbs"])
    standalone = capsys.readouterr()
    assert standalone == plain and calls == []

    _fake_load(monkeypatch, [])
    cli.main(["search", "anything", "--json", "--json-thumbs"])
    assert json.loads(capsys.readouterr().out) == [] and calls == []

    _fake_load(monkeypatch, hits)
    seen = {}
    monkeypatch.setattr(cli, "ensure_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(cli, "export_clips", lambda res, out_dir: seen.setdefault("export", list(res)) and [])
    monkeypatch.setattr(cli, "write_csv", lambda res, path: seen.setdefault("csv", list(res)))
    monkeypatch.setattr(cli, "write_srt", lambda res, path: seen.setdefault("srt", list(res)))
    monkeypatch.setattr(cli, "write_html_report", lambda res, path, query="": seen.setdefault("html", list(res)))

    cli.main([
        "search", "anything", "--json", "--json-thumbs",
        "--export", str(tmp_path / "clips"),
        "--csv", str(tmp_path / "out.csv"),
        "--srt", str(tmp_path / "out.srt"),
        "--html", str(tmp_path / "out.html"),
    ])
    parsed = json.loads(capsys.readouterr().out)
    assert parsed == [{**HIT, "thumb": "data:image/jpeg;base64,ok"}, missing_hit]
    assert calls == [
        (HIT["video"], HIT["t"], {"max_width": 160, "max_height": 160, "quality": 75}),
        (missing_hit["video"], missing_hit["t"], {"max_width": 160, "max_height": 160, "quality": 75}),
    ]
    assert hits == expected
    assert all(seen[k] == expected for k in ("export", "csv", "srt", "html"))


def test_search_json_thumbs_interactive(monkeypatch, capsys):
    _fake_load(monkeypatch, [dict(HIT)])
    monkeypatch.setattr(report, "extract_thumbnail", lambda video, t, **kw: "data:image/jpeg;base64,ok")
    prompts = iter(["red", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(prompts))

    cli.main(["search", "--json", "--json-thumbs"])
    assert json.loads(capsys.readouterr().out) == [{**HIT, "thumb": "data:image/jpeg;base64,ok"}]
