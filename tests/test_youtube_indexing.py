"""Indexing from YouTube URLs (issue #7): yt-dlp download to a temp file, the
--max-download-mb cap passthrough, URL identity in metadata and temp cleanup.
yt-dlp itself is mocked, so CI needs no network and does not need yt-dlp installed."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import vidsearch.youtube as youtube
from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex
from vidsearch.youtube import download_youtube_to_temp, is_youtube_url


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


def _leftover_temp_artifacts():
    """Both the single temp files (vidsearch-*.mp4) and the yt-dlp staging dirs (vidsearch-yt-*)."""
    return list(Path(tempfile.gettempdir()).glob("vidsearch-*"))


def _leftover_staging_dirs():
    return list(Path(tempfile.gettempdir()).glob("vidsearch-yt-*"))


class _FakeYtDlp:
    """Stands in for `python -m yt_dlp`: honours the -o template, records every invocation."""

    def __init__(self, ext="mp4", nbytes=128, exit_code=0):
        self.ext = ext
        self.nbytes = nbytes
        self.exit_code = exit_code
        self.calls = []

    def __call__(self, cmd):
        self.calls.append(cmd)
        if self.exit_code:
            return self.exit_code
        if self.nbytes is None:  # exits 0 but writes nothing, like a --max-filesize skip
            return 0
        out = Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", self.ext))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"v" * self.nbytes)
        return 0


@pytest.fixture
def fake_ytdlp(monkeypatch):
    """Make yt-dlp look installed and replace its runner; yields the recording fake."""
    monkeypatch.setattr(youtube, "_yt_dlp_available", lambda: True)
    fake = _FakeYtDlp()
    monkeypatch.setattr(youtube, "_run_ytdlp", fake)
    return fake


# ---- URL detection ----

def test_is_youtube_url_matches_video_urls():
    assert is_youtube_url("https://www.youtube.com/watch?v=abc")
    assert is_youtube_url("https://youtube.com/watch?v=abc&t=30s")
    assert is_youtube_url("https://youtu.be/abc?t=1")
    assert is_youtube_url("https://m.youtube.com/watch?v=abc")
    assert is_youtube_url("https://music.youtube.com/watch?v=abc")
    assert is_youtube_url("https://www.youtube.com/shorts/abc")
    assert is_youtube_url("https://www.youtube.com/embed/abc")
    assert is_youtube_url("https://www.youtube-nocookie.com/embed/abc")


def test_is_youtube_url_rejects_everything_else():
    assert not is_youtube_url("https://example.com/watch?v=abc")  # another site, same path
    assert not is_youtube_url("https://www.youtube.com/playlist?list=PL1")  # not a single video
    assert not is_youtube_url("https://www.youtube.com/@somechannel")  # channel, not a video
    assert not is_youtube_url("https://youtu.be/")  # bare domain
    assert not is_youtube_url("https://example.com/video.mp4")  # plain remote file
    assert not is_youtube_url("youtube.com/watch?v=abc")  # no scheme: a local path
    assert not is_youtube_url("/mnt/videos/clip.mp4")


# ---- download behaviour ----

def test_download_uses_best_single_stream_and_no_playlist(fake_ytdlp):
    path, nbytes = download_youtube_to_temp("https://www.youtube.com/watch?v=abc", max_mb=0)
    cmd = fake_ytdlp.calls[0]
    assert cmd[cmd.index("-f") + 1] == "b"  # best pre-merged stream: no ffmpeg merge step
    assert "--no-playlist" in cmd
    assert "--ignore-config" in cmd
    assert "--max-filesize" not in cmd  # max_mb=0 disables the cap, so the flag is omitted
    assert cmd[-1] == "https://www.youtube.com/watch?v=abc"
    assert nbytes == 128 and Path(path).stat().st_size == 128
    assert path.endswith(".mp4")
    assert _leftover_staging_dirs() == []  # staging dir removed, only the returned file remains
    Path(path).unlink()
    assert _leftover_temp_artifacts() == []


def test_download_maps_the_size_cap_to_yt_dlp(fake_ytdlp):
    path, _ = download_youtube_to_temp("https://youtu.be/abc", max_mb=5)
    cmd = fake_ytdlp.calls[0]
    assert cmd[cmd.index("--max-filesize") + 1] == str(5 << 20)
    Path(path).unlink()
    assert _leftover_staging_dirs() == []


def test_missing_yt_dlp_fails_with_install_hint(monkeypatch):
    monkeypatch.setattr(youtube, "_yt_dlp_available", lambda: False)
    fake = _FakeYtDlp()
    monkeypatch.setattr(youtube, "_run_ytdlp", fake)
    with pytest.raises(SystemExit, match=r'vidsearch\[yt\]'):
        download_youtube_to_temp("https://www.youtube.com/watch?v=abc")
    assert fake.calls == []  # nothing was invoked, no network was touched
    assert _leftover_temp_artifacts() == []


def test_ytdlp_failure_removes_everything(fake_ytdlp):
    fake_ytdlp.exit_code = 1
    with pytest.raises(SystemExit, match="yt-dlp failed"):
        download_youtube_to_temp("https://www.youtube.com/watch?v=abc")
    assert _leftover_temp_artifacts() == []


def test_ytdlp_skipping_the_file_reports_the_cap(fake_ytdlp):
    fake_ytdlp.nbytes = None  # yt-dlp exits 0 without writing a file, like a --max-filesize skip
    with pytest.raises(SystemExit, match="no file for"):
        download_youtube_to_temp("https://www.youtube.com/watch?v=abc")
    assert _leftover_temp_artifacts() == []


# ---- integration with the URL plumbing (issue #91) ----

def test_add_url_indexes_youtube_video_under_url_identity(fake_ytdlp, capsys):
    url = "https://www.youtube.com/watch?v=abc"
    vs = _vs()
    assert vs.add_path(url) == 2
    assert {m["video"] for m in vs.index.metas} == {url}  # URL, not the temp path
    assert vs.videos[url]["size"] == 128  # manifest records the downloaded size
    assert "downloaded 128 bytes from" in capsys.readouterr().out
    assert _leftover_temp_artifacts() == []  # temp file removed after indexing


def test_youtube_url_reindexes_on_incremental_runs(fake_ytdlp, monkeypatch, capsys):
    url = "https://www.youtube.com/watch?v=abc"
    vs = _vs()
    vs.add_path(url)
    capsys.readouterr()
    monkeypatch.setattr("vidsearch.core.remote_size", lambda u, timeout=15: 999)  # page size never matches
    assert vs.add_path(url, incremental=True) == 2  # re-downloaded: YouTube has no stable size
    assert len(vs.index.metas) == 4


def test_non_youtube_urls_still_use_the_plain_downloader(fake_ytdlp, monkeypatch, tmp_path):
    calls = []

    def fake_download(url, max_mb, suffix):
        calls.append((url, max_mb, suffix))
        return str(tmp_path / "x.mp4"), 10

    monkeypatch.setattr("vidsearch.core.download_to_temp", fake_download)
    assert _vs().add_path("https://example.com/video.mp4", max_download_mb=7) == 2
    assert calls == [("https://example.com/video.mp4", 7, ".mp4")]
    assert fake_ytdlp.calls == []  # yt-dlp was never involved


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


def test_cli_indexes_youtube_url_and_search_shows_the_url(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(ENCODERS, "test-color", _ColorEncoder)

    video = tmp_path / "downloaded.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (32, 32))
    try:
        assert writer.isOpened(), "OpenCV could not create the MJPG test video"
        for color in [(255, 0, 0), (0, 255, 0)]:
            frame = np.full((32, 32, 3), color, dtype=np.uint8)
            for _ in range(4):
                writer.write(frame)
    finally:
        writer.release()

    def fake_run(cmd):  # pretend yt-dlp "downloaded" the real video into the -o template
        Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", "avi")).write_bytes(video.read_bytes())
        return 0

    monkeypatch.setattr(youtube, "_yt_dlp_available", lambda: True)
    monkeypatch.setattr(youtube, "_run_ytdlp", fake_run)

    url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    db = tmp_path / "db"
    main(["index", url, "--encoder", "test-color", "--fps", "1", "--out", str(db)])
    capsys.readouterr()

    main(["search", "red", "--db", str(db), "--window", "0", "-k", "4", "--json"])
    hits = json.loads(capsys.readouterr().out)
    assert hits and all(hit["video"] == url for hit in hits)
    assert _leftover_temp_artifacts() == []
