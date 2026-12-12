"""Indexing YouTube URLs (issue #7) on top of the remote-URL plumbing (issue #91).

YouTube pages are not direct video files, so the plain urllib downloader cannot
fetch them; yt-dlp can. yt-dlp is an optional dependency: install it with
`pip install "vidsearch[yt]"`. Everything else — temp-file lifecycle, the
`--max-download-mb` cap, URL-as-identity in metadata — is shared with issue #91.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from .remote import DEFAULT_MAX_DOWNLOAD_MB

_YT_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "youtube-nocookie.com"}
_YT_VIDEO_PATHS = ("/watch", "/shorts/", "/embed/", "/live/")


def is_youtube_url(url: str) -> bool:
    """True when `url` points at a YouTube *video* (watch, youtu.be, shorts, embed, live).

    Playlist, channel and feed URLs are deliberately not matched: they are not
    "a video source", and silently downloading a whole playlist is never what an
    `index PATH` run means. Non-http(s) schemes are never YouTube.
    """
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = parsed.netloc.lower().split("@")[-1].split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    if host not in _YT_HOSTS:
        return False
    if host == "youtu.be":
        return bool(parsed.path.strip("/"))  # youtu.be/<id> is always a video
    return parsed.path.startswith(_YT_VIDEO_PATHS)


def _yt_dlp_available() -> bool:
    return importlib.util.find_spec("yt_dlp") is not None


def _run_ytdlp(cmd: "list[str]") -> int:
    """Run yt-dlp as `python -m yt_dlp` (works whenever the package is installed, even off PATH)."""
    return subprocess.run(cmd, check=False).returncode


def _discard(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def download_youtube_to_temp(url: str, max_mb: int = DEFAULT_MAX_DOWNLOAD_MB) -> "tuple[str, int]":
    """Download a YouTube video's best pre-merged stream to a temp file; return `(temp_path, bytes)`.

    Same contract as `remote.download_to_temp`, so `core.add_url` treats YouTube
    and direct http(s) sources identically: the temp file is removed on every
    failure, and the cap (`max_mb`, 0 disables it) maps to yt-dlp's
    `--max-filesize` — a file yt-dlp knows is larger is skipped, never downloaded.

    `-f b` picks the best stream that already contains video and audio (no
    post-download merge, so ffmpeg is not required), `--no-playlist` keeps a
    `watch?v=...&list=...` URL to just that video, and `--ignore-config` stops a
    user yt-dlp config from changing what gets downloaded. yt-dlp's own progress
    output streams to the terminal, so a long download is never silent.
    """
    if not _yt_dlp_available():
        raise SystemExit(
            f"yt-dlp is required to index {url}; install it with: pip install \"vidsearch[yt]\""
        )
    max_bytes = max(0, int(max_mb)) * (1 << 20)
    work = tempfile.mkdtemp(prefix="vidsearch-yt-")
    tmp = None
    try:
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "-f", "b",  # best single file that already has video+audio: no ffmpeg merge step
            "--no-playlist",  # a watch URL that also carries list=... stays one video
            "--ignore-config",  # a user yt-dlp config must not change what we download
            "--no-warnings",
            "-o", os.path.join(work, "video.%(ext)s"),
            url,
        ]
        if max_bytes:
            cmd += ["--max-filesize", str(max_bytes)]
        rc = _run_ytdlp(cmd)
        if rc != 0:
            raise SystemExit(f"yt-dlp failed for {url} (exit {rc}); see the yt-dlp output above")
        produced = [p for p in Path(work).iterdir() if p.is_file() and not p.name.endswith(".part")]
        if not produced:
            raise SystemExit(
                f"yt-dlp produced no file for {url} (usually skipped by --max-filesize; "
                f"raise --max-download-mb to allow it)"
            )
        src = produced[0]
        size = src.stat().st_size
        fd, tmp = tempfile.mkstemp(prefix="vidsearch-", suffix=src.suffix or ".mp4")
        os.close(fd)
        try:
            os.replace(str(src), tmp)  # staging dir and mkstemp share the temp filesystem
        except OSError:
            _discard(tmp)
            raise
        return tmp, size
    except SystemExit:
        if tmp is not None:
            _discard(tmp)
        raise
    except Exception as e:
        if tmp is not None:
            _discard(tmp)
        raise SystemExit(f"Could not download {url} with yt-dlp: {e}") from None
    finally:
        shutil.rmtree(work, ignore_errors=True)
