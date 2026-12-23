"""Which hits come back and in what order."""
import json
import os

from ._config import configurable
from ._shared import parse_time

ORDER = 70


def _load_json(path):
    """Parsed JSON at ``path``, or None if it is missing or unreadable."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def video_names(db):
    """Base names of the videos in the index at ``db``; [] if it cannot be read.

    Reads the ``videos`` manifest in config.json and falls back to metas.json for
    older indexes. Only JSON is read, so tab completion stays instant.
    """
    config = _load_json(os.path.join(db, "config.json"))
    videos = config.get("videos") if isinstance(config, dict) else None
    if not videos:
        saved = _load_json(os.path.join(db, "metas.json"))  # numpy/faiss: {"index": ..., "metas": [...]}
        metas = saved.get("metas") if isinstance(saved, dict) else None
        videos = [m.get("video") for m in metas if isinstance(m, dict)] if isinstance(metas, list) else []
    return sorted({os.path.basename(v) for v in videos if isinstance(v, str) and v})

# with no config.json, it returned None without trying
# metas.json, and argcomplete expects a list


def complete_videos(parsed_args=None, **_):
    """Tab-completion callback for --video: names from the index at --db."""
    return video_names(getattr(parsed_args, "db", None) or ".vidsearch")


def register(index, search) -> None:
    configurable(search, "-k", type=int, default=5)
    # Paging is per-invocation, so --offset is deliberately not settable from the config file:
    # a stored default offset would silently hide the top results of every search.
    search.add_argument("--offset", type=int, default=0, metavar="N",
                        help="skip the first N results (default: 0)")
    configurable(search, "--mode", default="auto", choices=["auto", "visual", "speech", "text", "hybrid"])
    search.add_argument("--sort", default="score", choices=["score", "time"],
                        help="sort results by score (default) or time (chronological)")
    search.add_argument("--video", dest="videos", action="append", metavar="NAME_OR_GLOB",
                        help="restrict results to matching videos, e.g. --video lecture1.mp4 "
                             "or --video 'lecture*' (repeat)").completer = complete_videos
    search.add_argument("--speaker", dest="speakers", action="append", metavar="LABEL",
                        help="restrict results to one speaker, e.g. --speaker SPEAKER_00 (repeat); "
                             "the index must have been built with --transcribe --diarize")
    search.add_argument("--top-per-video", type=int, metavar="N", help="return at most N hits per video")
    search.add_argument("--window", type=float, default=3.0, metavar="SECONDS",
                        help="merge hits from the same video within SECONDS (default: 3)")
    search.add_argument("--from", dest="t_from", type=parse_time, metavar="TIME",
                        help="only show hits at/after TIME, e.g. 90 or 1:30")
    search.add_argument("--to", dest="t_to", type=parse_time, metavar="TIME",
                        help="only show hits at/before TIME, e.g. 300 or 5:00")
