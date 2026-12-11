"""Indexing from http(s) URLs (issue #91): temp download, size cap, URL identity,
incremental skip and temp-file cleanup. Everything runs against a local HTTP
server, so CI needs no network access."""
import functools
import http.server
import json
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.remote import download_to_temp, is_url
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.ones(4, dtype="float32") for _ in texts]

    def encode_images(self, imgs):
        return np.zeros((len(imgs), 4), dtype="float32")


class _FakeExtractor:
    """Yields two frames from any path, like the real extractors would for a valid video."""

    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        yield 0.0, Image.new("RGB", (4, 4))
        yield 1.0, Image.new("RGB", (4, 4))


def _vs() -> VidSearch:
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.extractor = _FakeExtractor()
    vs.batch_size = 32
    vs.index = NumpyIndex()
    vs.transcriber = None
    vs.transcript = TranscriptIndex()
    vs.ocr = None
    vs.ocr_every = 2.0
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    vs.videos = {}
    return vs


def _leftover_temp_videos():
    return list(Path(tempfile.gettempdir()).glob("vidsearch-*.mp4"))


@pytest.fixture
def http_server(tmp_path):
    """Serve tmp_path over a local HTTP server; yields its base URL."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


class _NoLengthHandler(http.server.BaseHTTPRequestHandler):
    """Streams a 2 MiB body without Content-Length, like a sloppy HTTP server."""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        self.wfile.write(b"x" * (2 << 20))

    def log_message(self, *args):
        pass


def test_is_url_matches_only_http_schemes():
    assert is_url("http://example.com/v.mp4")
    assert is_url("HTTPS://example.com/v.mp4")
    assert not is_url("file:///tmp/v.mp4")
    assert not is_url("ftp://example.com/v.mp4")
    assert not is_url("/mnt/videos/v.mp4")
    assert not is_url("videos/v.mp4")


def test_add_path_indexes_url_and_keeps_url_identity(http_server, tmp_path, capsys):
    (tmp_path / "clip.mp4").write_bytes(b"junk")
    url = f"{http_server}/clip.mp4"

    vs = _vs()
    assert vs.add_path(url) == 2
    assert {m["video"] for m in vs.index.metas} == {url}  # URL, not the temp path
    assert vs.videos[url]["size"] == 4  # manifest records the downloaded size
    assert "downloaded 4 bytes from" in capsys.readouterr().out
    assert _leftover_temp_videos() == []  # temp file removed after indexing


def test_incremental_url_skips_unchanged_remote(http_server, tmp_path, capsys):
    (tmp_path / "clip.mp4").write_bytes(b"junk")
    url = f"{http_server}/clip.mp4"

    vs = _vs()
    vs.add_path(url)
    capsys.readouterr()
    assert vs.add_path(url, incremental=True) == 0
    out = capsys.readouterr().out
    assert "skipping" in out and url in out
    assert len(vs.index.metas) == 2  # nothing re-indexed


def test_incremental_url_reindexes_when_remote_changed(http_server, tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"junk")
    url = f"{http_server}/clip.mp4"

    vs = _vs()
    vs.add_path(url)
    (tmp_path / "clip.mp4").write_bytes(b"junk-junk")  # server now reports a different size
    assert vs.add_path(url, incremental=True) == 2  # re-indexed, frames appended
    assert len(vs.index.metas) == 4


def test_size_cap_rejects_oversized_url_before_download(http_server, tmp_path, capsys):
    (tmp_path / "big.mp4").write_bytes(b"\0" * (2 << 20))  # 2 MiB
    url = f"{http_server}/big.mp4"

    vs = _vs()
    with pytest.raises(SystemExit, match="over the 1 MB download limit"):
        vs.add_path(url, max_download_mb=1)
    assert vs.index.metas == []  # nothing was indexed
    assert _leftover_temp_videos() == []
    assert "downloaded" not in capsys.readouterr().out


def test_stream_cut_off_when_server_sends_no_content_length():
    """With no Content-Length, the byte counter must cut the stream off mid-download."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _NoLengthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/video.mp4"
    try:
        with pytest.raises(SystemExit, match="exceeded the 1 MB download limit"):
            download_to_temp(url, max_mb=1)
    finally:
        server.shutdown()
    assert _leftover_temp_videos() == []  # the half-written temp file was removed


def test_non_http_scheme_is_rejected():
    with pytest.raises(SystemExit, match="Only http:// and https://"):
        download_to_temp("ftp://example.com/video.mp4")
    with pytest.raises(SystemExit, match="Only http:// and https://"):
        _vs().add_url("file:///tmp/video.mp4")


def test_download_failure_removes_temp_file():
    with pytest.raises(SystemExit, match="Could not download"):
        download_to_temp("http://127.0.0.1:1/no-video.mp4", max_mb=1)  # port 1: refused instantly
    assert _leftover_temp_videos() == []


# ---- end-to-end through the CLI ----

import cv2  # noqa: E402  (heavy import, only needed for the CLI test)

from vidsearch.cli import main  # noqa: E402
from vidsearch.encoders.base import Encoder  # noqa: E402
from vidsearch.registry import ENCODERS  # noqa: E402


class _ColorEncoder(Encoder):
    """Embed frames and color names as one-hot RGB vectors (same stub as test_cli_video)."""

    dim = 3
    _vectors = np.eye(3, dtype=np.float32)

    def encode_images(self, images):
        channels = [np.asarray(image).mean(axis=(0, 1)).argmax() for image in images]
        return self._vectors[channels]

    def encode_text(self, texts):
        colors = ("red", "green", "blue")
        return self._vectors[[colors.index(text) for text in texts]]


def test_cli_indexes_url_and_search_shows_the_url(http_server, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(ENCODERS, "test-color", _ColorEncoder)
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (32, 32))
    try:
        assert writer.isOpened(), "OpenCV could not create the MJPG test video"
        for color in [(255, 0, 0), (0, 255, 0)]:
            frame = np.full((32, 32, 3), color, dtype=np.uint8)
            for _ in range(4):
                writer.write(frame)
    finally:
        writer.release()

    db = tmp_path / "db"
    main(["index", f"{http_server}/clip.mp4", "--encoder", "test-color", "--fps", "1", "--out", str(db)])
    capsys.readouterr()

    main(["search", "red", "--db", str(db), "--window", "0", "-k", "4", "--json"])
    hits = json.loads(capsys.readouterr().out)
    assert hits and all(hit["video"] == f"{http_server}/clip.mp4" for hit in hits)
    assert _leftover_temp_videos() == []
