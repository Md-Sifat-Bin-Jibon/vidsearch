"""Watch a folder and index new or changed videos as they appear (issue #90).
"""
import os
import queue
import sys
import time
from typing import Callable, Dict, Optional, Set

from .core import VIDEO_EXT

INSTALL_HINT = 'vidsearch watch needs watchdog: pip install "vidsearch[watch]"'


def require_watchdog():
    """Import watchdog, or exit with the install hint. Returns (FileSystemEventHandler, Observer)."""
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError:
        raise SystemExit(INSTALL_HINT) from None
    return FileSystemEventHandler, Observer


def _is_video(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VIDEO_EXT


def _event_path(event) -> Optional[str]:
    """The video file an event is about, or None for folders, deletions and non-video files."""
    if getattr(event, "is_directory", False):
        return None
    if event.event_type == "moved":
        path = getattr(event, "dest_path", "")  # e.g. a browser renaming video.mp4.part to video.mp4
    elif event.event_type in ("created", "modified"):
        path = event.src_path
    else:
        return None
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    return os.path.abspath(path) if path and _is_video(path) else None


def wait_until_settled(paths: Set[str], settle: float,
                       sleep: Callable[[float], None] = time.sleep) -> Set[str]:
    """Wait until every file in `paths` keeps the same size for `settle` seconds.

    A file that is still being copied grows between two checks, so it is not
    indexed half-written. Files that disappear meanwhile are dropped. Returns
    the files that are still there.
    """
    last: Dict[str, int] = {}
    while True:
        sizes: Dict[str, int] = {}
        for p in paths:
            try:
                sizes[p] = os.path.getsize(p)
            except OSError:
                continue
        if sizes == last:
            return set(sizes)
        last = sizes
        sleep(settle)


def watch(
    vs,
    folder: str,
    db: str,
    settle: float = 2.0,
    poll: float = 0.5,
    workers: int = 1,
    sleep: Callable[[float], None] = time.sleep,
    stop: Optional[Callable[[], bool]] = None,
) -> int:
    """Index `folder` into `vs`, then keep indexing new or changed videos until Ctrl+C.

    Every update re-scans the whole folder with `add_path(incremental=True,
    save_to=db)`, so unchanged videos are skipped and the index is saved after
    each video. A video that is overwritten in place is indexed again and its
    old frames stay in the index (no backend can delete vectors yet).

    Ctrl+C stops the watcher without a traceback. The index on disk is the one
    saved after the last finished video; a video interrupted half-way is
    indexed again on the next run.

    `sleep` and `stop` exist for tests. `stop` is checked between polls and
    ends the loop when it returns True. Returns the number of frames indexed.
    """
    FileSystemEventHandler, Observer = require_watchdog()

    if not os.path.isdir(folder):
        raise SystemExit(f"not a folder: {folder}")
    folder = os.path.abspath(folder)
    events: "queue.Queue[str]" = queue.Queue()

    class _Handler(FileSystemEventHandler):  # type: ignore[valid-type,misc]  # resolved at runtime by require_watchdog()
        def on_any_event(self, event):  # runs in the observer thread
            path = _event_path(event)
            if path is not None:
                events.put(path)

    observer = Observer()
    observer.schedule(_Handler(), folder, recursive=True)
    observer.start()  # start before the first scan, so files copied in meanwhile are not missed
    total = 0
    try:
        total += vs.add_path(folder, workers=workers, incremental=True, save_to=db)
        print(f"watching {folder} (Ctrl+C to stop)", file=sys.stderr)
        while not (stop is not None and stop()):
            try:
                pending = {events.get(timeout=poll)}  # a timeout keeps Ctrl+C responsive on Windows
            except queue.Empty:
                continue
            # A copy fires many events; keep collecting until every file seen so far has settled,
            # so the re-scan does not pick up a second video that is still being copied.
            while True:
                while True:
                    try:
                        pending.add(events.get_nowait())
                    except queue.Empty:
                        break
                pending = wait_until_settled(pending, settle, sleep)
                if events.empty():
                    break
            if pending:
                total += vs.add_path(folder, workers=workers, incremental=True, save_to=db)
    except KeyboardInterrupt:
        print("\nstopped watching", file=sys.stderr)
    finally:
        observer.stop()
        observer.join()
    return total
