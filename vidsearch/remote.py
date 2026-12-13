"""Downloading remote http(s) videos to temp files so they can be indexed (issue #91).

No new dependencies: everything here is plain urllib streaming. The rest of the
codebase only needs `is_url`, `remote_size` and `download_to_temp`.
"""
import os
import tempfile
import urllib.request
from urllib.parse import urlparse

DEFAULT_MAX_DOWNLOAD_MB = 2000

_CHUNK = 1 << 20  # read the stream 1 MiB at a time so a huge URL never bloats RAM


def is_url(path: str) -> bool:
    """True when `path` points at a remote http(s) resource rather than a local file."""
    return path.lower().startswith(("http://", "https://"))


def remote_size(url: str, timeout: int = 15) -> "int | None":
    """Content-Length of `url` from a HEAD request, or None when it cannot be determined.

    Best effort by design: a server that refuses HEAD, answers slowly or omits the
    header simply yields None, and callers treat the resource as unknown-sized.
    """
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n is not None else None
    except Exception:
        return None


def _discard(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def download_to_temp(url: str, max_mb: int = DEFAULT_MAX_DOWNLOAD_MB, suffix: str = ".mp4") -> "tuple[str, int]":
    """Stream `url` into a temp file and return `(temp_path, bytes_downloaded)`.

    The size cap is enforced twice: a Content-Length that already exceeds `max_mb`
    aborts before the download starts, and bytes are counted while streaming so a
    server that never sent a length is cut off mid-download instead of filling the
    disk. `max_mb=0` disables the cap. Only http/https schemes are accepted; the
    temp file is removed whenever the download fails, so no half-written videos
    are ever left behind.
    """
    scheme = urlparse(url).scheme.lower()
    if scheme not in ("http", "https"):
        raise SystemExit(f"Only http:// and https:// URLs are supported, got: {url}")
    max_bytes = max(0, int(max_mb)) * (1 << 20)
    total = remote_size(url)
    if max_bytes and total is not None and total > max_bytes:
        raise SystemExit(
            f"{url} is {total / (1 << 20):.1f} MB, over the {max_mb:g} MB download limit "
            f"(raise --max-download-mb to allow it)"
        )
    fd, tmp = tempfile.mkstemp(prefix="vidsearch-", suffix=suffix)
    os.close(fd)
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            got = 0
            while True:
                chunk = r.read(_CHUNK)
                if not chunk:
                    break
                got += len(chunk)
                if max_bytes and got > max_bytes:
                    raise SystemExit(
                        f"{url} exceeded the {max_mb:g} MB download limit after "
                        f"{got / (1 << 20):.1f} MB (the server sent no usable Content-Length)"
                    )
                f.write(chunk)
    except SystemExit:
        _discard(tmp)
        raise
    except Exception as e:
        _discard(tmp)
        raise SystemExit(f"Could not download {url}: {e}") from None
    return tmp, got
