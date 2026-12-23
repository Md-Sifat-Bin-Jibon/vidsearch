"""`vidsearch index` with several paths, glob patterns, URLs and --from-list (issue #40)."""
import functools
import http.server
import io
import logging
import os
import sys
import threading

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.sources import expand_inputs, has_glob
from vidsearch.transcript import TranscriptIndex


def _touch(root, *names):
    for name in names:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


def _rel(root, paths):
    return [os.path.relpath(p, root).replace("\\", "/") for p in paths]


# ---- expand_inputs ----

def test_has_glob():
    assert has_glob("videos/*.mp4") and has_glob("clip?.mkv") and has_glob("[ab].mp4")
    assert not has_glob("videos/clip.mp4")


def test_glob_keeps_only_videos_sorted(tmp_path):
    _touch(tmp_path, "b.mp4", "a.mp4", "notes.txt", "c.MKV")
    got = expand_inputs([str(tmp_path / "*")])
    assert _rel(tmp_path, got) == ["a.mp4", "b.mp4", "c.MKV"]
    assert all(os.path.isabs(p) for p in got)


def test_recursive_glob(tmp_path):
    _touch(tmp_path, "top.mkv", "x/one.mkv", "x/y/two.mkv", "x/y/skip.mp4")
    got = expand_inputs([str(tmp_path / "**" / "*.mkv")])
    assert _rel(tmp_path, got) == ["top.mkv", "x/one.mkv", "x/y/two.mkv"]


def test_glob_matching_a_folder_walks_it(tmp_path):
    _touch(tmp_path, "day1/a.mp4", "day2/b.mp4", "other/c.mp4")
    assert _rel(tmp_path, expand_inputs([str(tmp_path / "day*")])) == ["day1/a.mp4", "day2/b.mp4"]


def test_several_inputs_keep_order_and_drop_duplicates(tmp_path):
    _touch(tmp_path, "a.mp4", "b.mp4", "dir/c.mp4")
    got = expand_inputs([str(tmp_path / "b.mp4"), str(tmp_path / "dir"), str(tmp_path / "*.mp4")])
    assert _rel(tmp_path, got) == ["b.mp4", "dir/c.mp4", "a.mp4"]


def test_explicit_file_is_kept_whatever_its_extension(tmp_path):
    _touch(tmp_path, "capture.mts")
    assert _rel(tmp_path, expand_inputs([str(tmp_path / "capture.mts")])) == ["capture.mts"]


def test_missing_path_and_empty_glob_fail_clearly(tmp_path):
    with pytest.raises(SystemExit, match="File not found: nope.mp4"):
        expand_inputs(["nope.mp4"])
    with pytest.raises(SystemExit, match=r"No videos match '.*\*\.webm'"):
        expand_inputs([str(tmp_path / "*.webm")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="No videos to index"):
        expand_inputs([str(tmp_path / "empty")])


# ---- --from-list ----

def test_list_file_entries_are_relative_to_the_list(tmp_path, monkeypatch):
    _touch(tmp_path, "lib/a.mp4", "lib/b.mkv", "lib/sub/c.mp4", "abs.mp4")
    (tmp_path / "lib" / "files.txt").write_text(
        f"# my videos\n\na.mp4\n  sub/*.mp4  \n{tmp_path / 'abs.mp4'}\nb.mkv\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)  # not the list's folder
    got = expand_inputs([], str(tmp_path / "lib" / "files.txt"))
    assert _rel(tmp_path, got) == ["lib/a.mp4", "lib/sub/c.mp4", "abs.mp4", "lib/b.mkv"]


@pytest.mark.parametrize("encoding", ["utf-16", "utf-8-sig"])
def test_list_file_from_windows_powershell(tmp_path, encoding):
    """PowerShell 5.1 `>` writes UTF-16 with a BOM; Notepad may add a UTF-8 BOM."""
    _touch(tmp_path, "a.mp4", "b.mp4")
    (tmp_path / "files.txt").write_bytes("a.mp4\r\nb.mp4\r\n".encode(encoding))
    assert _rel(tmp_path, expand_inputs([], str(tmp_path / "files.txt"))) == ["a.mp4", "b.mp4"]


def test_list_from_stdin(tmp_path, monkeypatch):
    _touch(tmp_path, "a.mp4", "b.mp4")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO("b.mp4\na.mp4\n"))
    assert _rel(tmp_path, expand_inputs([], "-")) == ["b.mp4", "a.mp4"]


@pytest.mark.parametrize("data", ["\ufeffb.mp4\r\na.mp4\r\n".encode("utf-8"), "b.mp4\r\na.mp4\r\n".encode("utf-16")])
def test_list_from_stdin_piped_by_powershell(tmp_path, monkeypatch, data):
    """PowerShell prefixes text piped to a program with a BOM."""
    _touch(tmp_path, "a.mp4", "b.mp4")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data), encoding="utf-8"))
    assert _rel(tmp_path, expand_inputs([], "-")) == ["b.mp4", "a.mp4"]


def test_list_errors_name_the_list(tmp_path):
    (tmp_path / "files.txt").write_text("gone.mp4\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"File not found: gone\.mp4 \(listed in .*files\.txt\)"):
        expand_inputs([], str(tmp_path / "files.txt"))
    with pytest.raises(SystemExit, match="File not found: .*missing.txt"):
        expand_inputs([], str(tmp_path / "missing.txt"))


def test_urls_pass_through_untouched(tmp_path):
    """A URL is never resolved as a path or expanded as a glob ('?' starts its query string)."""
    _touch(tmp_path, "a.mp4")
    url = "https://example.com/watch?v=abc&t=10"
    (tmp_path / "files.txt").write_text(f"a.mp4\n{url}\nhttp://example.com/b.mp4\n{url}\n", encoding="utf-8")
    got = expand_inputs([url], str(tmp_path / "files.txt"))
    assert got[0] == url and got[2:] == ["http://example.com/b.mp4"]
    assert _rel(tmp_path, [got[1]]) == ["a.mp4"]
    assert len(got) == 3  # the repeated URL is indexed once


# ---- CLI wiring ----

def _run_index(monkeypatch, *args):
    calls = {}

    class FakeVidSearch:
        def __init__(self, **kwargs):
            calls["init"] = True

        def add_path(self, path, workers=1, incremental=False, save_to=None, max_download_mb=2000):
            calls["add_path"] = path

        def add_videos(self, paths, workers=1, incremental=False, save_to=None, max_download_mb=2000):
            calls["add_videos"] = list(paths)
            calls["workers"] = workers
            calls["max_download_mb"] = max_download_mb

        def save(self, path):
            calls["out"] = path

    monkeypatch.setattr(cli, "VidSearch", FakeVidSearch)
    cli.main(["index", *args, "-o", "idx"])
    return calls


def test_cli_glob_indexes_the_expanded_files(tmp_path, monkeypatch):
    _touch(tmp_path, "a.mp4", "b.mkv", "notes.txt")
    calls = _run_index(monkeypatch, str(tmp_path / "*"), "--workers", "2")
    assert _rel(tmp_path, calls["add_videos"]) == ["a.mp4", "b.mkv"]
    assert calls["workers"] == 2 and "add_path" not in calls


def test_cli_several_paths_from_shell_expansion(tmp_path, monkeypatch):
    _touch(tmp_path, "a.mp4", "b.mp4")
    calls = _run_index(monkeypatch, str(tmp_path / "b.mp4"), str(tmp_path / "a.mp4"))
    assert _rel(tmp_path, calls["add_videos"]) == ["b.mp4", "a.mp4"]


def test_cli_from_list_without_a_path(tmp_path, monkeypatch):
    _touch(tmp_path, "a.mp4")
    (tmp_path / "files.txt").write_text("a.mp4\n", encoding="utf-8")
    calls = _run_index(monkeypatch, "--from-list", str(tmp_path / "files.txt"))
    assert _rel(tmp_path, calls["add_videos"]) == ["a.mp4"]


def test_cli_single_path_keeps_add_path(tmp_path, monkeypatch):
    calls = _run_index(monkeypatch, str(tmp_path))
    assert calls["add_path"] == str(tmp_path) and "add_videos" not in calls


def test_cli_list_with_url_passes_the_download_cap(tmp_path, monkeypatch):
    _touch(tmp_path, "a.mp4")
    (tmp_path / "files.txt").write_text("a.mp4\nhttps://example.com/v.mp4?x=1\n", encoding="utf-8")
    calls = _run_index(monkeypatch, "--from-list", str(tmp_path / "files.txt"), "--max-download-mb", "50")
    assert calls["add_videos"][1] == "https://example.com/v.mp4?x=1"
    assert calls["max_download_mb"] == 50


def test_cli_single_url_keeps_add_path(monkeypatch):
    calls = _run_index(monkeypatch, "https://example.com/v.mp4?x=1")
    assert calls["add_path"] == "https://example.com/v.mp4?x=1" and "add_videos" not in calls


def test_cli_bad_inputs_fail_before_loading_the_model(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="Give a video file, folder, glob pattern or URL"):
        _run_index(monkeypatch)
    calls = {}
    monkeypatch.setattr(cli, "VidSearch", lambda **kw: calls.setdefault("init", True))
    with pytest.raises(SystemExit, match="No videos match"):
        cli.main(["index", str(tmp_path / "*.mp4")])
    assert "init" not in calls


# ---- VidSearch.add_videos ----

class _StubEncoder:
    def encode_images(self, imgs):
        return np.zeros((len(imgs), 4), dtype="float32")


class _FakeExtractor:
    def frames(self, path):
        if "broken" in os.path.basename(path):
            raise SystemExit(f"Could not open video: {path}")
        yield 0.0, Image.new("RGB", (4, 4))
        yield 1.0, Image.new("RGB", (4, 4))


def test_add_videos_indexes_in_order_and_skips_broken_files(tmp_path, capsys):
    _touch(tmp_path, "b.mp4", "broken.mp4", "a.mp4")
    vs = _stub_vs()

    n = vs.add_videos([str(tmp_path / "b.mp4"), str(tmp_path / "broken.mp4"), str(tmp_path / "a.mp4")])

    assert n == 4
    assert [os.path.basename(m["video"]) for m in vs.index.metas] == ["b.mp4", "b.mp4", "a.mp4", "a.mp4"]
    assert "skipped broken.mp4" in capsys.readouterr().err


def _stub_vs():
    vs = VidSearch.__new__(VidSearch)
    vs.encoder, vs.extractor, vs.batch_size, vs.index = _StubEncoder(), _FakeExtractor(), 32, NumpyIndex()
    vs.transcriber, vs.ocr, vs.ocr_every, vs.videos = None, None, 2.0, {}
    vs.transcript = TranscriptIndex()
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    return vs


@pytest.fixture
def served(tmp_path):
    """Serve tmp_path/www over a local HTTP server; yields its base URL."""
    www = tmp_path / "www"
    www.mkdir()
    (www / "remote.mp4").write_bytes(b"fake video bytes")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(www))
    handler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_add_videos_downloads_urls_from_a_list(tmp_path, served, capsys):
    """A list mixing a file, a URL and a dead URL: the URL is indexed under its URL, the dead one skipped."""
    _touch(tmp_path, "local.mp4")
    (tmp_path / "files.txt").write_text(
        f"local.mp4\n{served}/remote.mp4?token=1\n{served}/missing.mp4\n", encoding="utf-8"
    )
    vs = _stub_vs()

    n = vs.add_videos(expand_inputs([], str(tmp_path / "files.txt")), workers=4)

    assert n == 4
    videos = [m["video"] for m in vs.index.metas]
    assert os.path.basename(videos[0]) == "local.mp4" and videos[2] == f"{served}/remote.mp4?token=1"
    err = capsys.readouterr().err
    assert "--workers ignored" in err
    assert f"skipped {served}/missing.mp4" in err and "1 file(s) could not be fully indexed" in err


def test_add_videos_incremental_skips_an_unchanged_url(served, caplog):
    url = f"{served}/remote.mp4"
    vs = _stub_vs()
    vs.add_videos([url])
    with caplog.at_level(logging.INFO, logger="vidsearch.core"):
        assert vs.add_videos([url], incremental=True) == 0
    assert f"skipping {url} (already indexed, unchanged)" in caplog.text
