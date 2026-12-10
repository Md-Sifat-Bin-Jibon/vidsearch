"""Turn the inputs of `vidsearch index` (paths, glob patterns, URLs, a list file) into videos to index."""
import glob
import os
import sys
from typing import Iterable, List, Optional, Tuple

from .core import VIDEO_EXT, video_files
from .remote import is_url


def has_glob(path: str) -> bool:
    """True if `path` contains a glob wildcard (`*`, `?` or `[`)."""
    return any(c in path for c in "*?[")


def _decode(data: bytes) -> str:
    """Decode a list file: UTF-16 if it has a UTF-16 BOM (Windows PowerShell 5.1 `>`), else UTF-8."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8-sig")


def read_list(list_file: str) -> List[Tuple[str, str]]:
    """Read `list_file` (or stdin for `-`): one path or glob per line; blank lines and `#` comments are skipped.

    Returns `(entry, base_dir)` pairs. Relative entries are resolved against the list file's folder
    (the current folder for stdin), so a list keeps working when it is used from elsewhere.
    """
    if list_file == "-":
        # Read bytes where possible: PowerShell prefixes piped text with a BOM (UTF-8 or UTF-16).
        buffer = getattr(sys.stdin, "buffer", None)
        text = _decode(buffer.read()) if buffer is not None else sys.stdin.read().lstrip("\ufeff")
        base = os.getcwd()
    else:
        if not os.path.isfile(list_file):
            raise SystemExit(f"File not found: {list_file}")
        with open(list_file, "rb") as f:
            text = _decode(f.read())
        base = os.path.dirname(os.path.abspath(list_file))
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            entries.append((line, base))
    return entries


def _expand(entry: str, target: str, where: str) -> List[str]:
    if os.path.isdir(target):
        return video_files(target)
    if os.path.isfile(target):
        return [os.path.abspath(target)]  # an explicitly named file is indexed whatever its extension
    if has_glob(target):
        files = []
        for match in sorted(glob.glob(target, recursive=True)):
            if os.path.isdir(match):
                files.extend(video_files(match))
            elif os.path.splitext(match)[1].lower() in VIDEO_EXT:
                files.append(os.path.abspath(match))
        if not files:
            raise SystemExit(f"No videos match '{entry}'{where}")
        return files
    raise SystemExit(f"File not found: {entry}{where}")


def expand_inputs(paths: Iterable[str], list_file: Optional[str] = None) -> List[str]:
    """Expand video files, folders, glob patterns and URLs (plus the entries of `list_file`) into videos to index.

    Files come back as absolute paths; http(s) URLs are kept as they are, for `VidSearch.add_videos` to download.

    Order follows the inputs, each file or URL appears once, and folders and glob matches keep only video
    extensions. A missing path, or a pattern that matches no video, stops with a clear error before
    anything is indexed.
    """
    entries = [(p, None) for p in paths]
    if list_file:
        entries += read_list(list_file)
    out, seen = [], set()
    for entry, base in entries:
        if is_url(entry):  # downloaded later by add_videos; never a glob ('?' starts a query string)
            if entry not in seen:
                seen.add(entry)
                out.append(entry)
            continue
        target = entry if base is None or os.path.isabs(entry) else os.path.join(base, entry)
        where = "" if base is None else " (listed on stdin)" if list_file == "-" else f" (listed in {list_file})"
        for fp in _expand(entry, target, where):
            key = os.path.normcase(fp)
            if key not in seen:
                seen.add(key)
                out.append(fp)
    if not out:
        raise SystemExit("No videos to index: the given folders contain no video files.")
    return out
