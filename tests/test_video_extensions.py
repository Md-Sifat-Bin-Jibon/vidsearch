"""Folder indexing picks up every supported video extension and skips other files (issue #42)."""
from vidsearch.core import VIDEO_EXT, VidSearch


def _indexed_names(tmp_path, names):
    for name in names:
        (tmp_path / name).write_bytes(b"")
    vs = VidSearch.__new__(VidSearch)
    seen = []
    vs.add_video = lambda path, verbose=True: seen.append(path) or 0
    vs.add_path(str(tmp_path))
    return sorted(p.replace("\\", "/").rsplit("/", 1)[-1] for p in seen)


def test_new_extensions_are_supported():
    assert {".m4v", ".flv", ".wmv", ".mpg", ".mpeg", ".ts"} <= VIDEO_EXT
    assert {".mp4", ".mkv", ".mov", ".avi", ".webm"} <= VIDEO_EXT


def test_folder_indexing_filters_by_extension(tmp_path):
    videos = [f"clip{ext}" for ext in sorted(VIDEO_EXT)]
    others = ["notes.txt", "cover.jpg", "subs.srt", "audio.mp3", "noext"]
    assert _indexed_names(tmp_path, videos + others) == sorted(videos)


def test_folder_indexing_ignores_extension_case(tmp_path):
    assert _indexed_names(tmp_path, ["A.M4V", "B.Flv", "C.WMV", "D.txt"]) == ["A.M4V", "B.Flv", "C.WMV"]
