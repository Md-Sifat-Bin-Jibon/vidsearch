"""`vidsearch index --dry-run`: show what a run would index, without loading a model or writing anything."""
import math
import os
from typing import List, Optional

from .core import VIDEO_EXT, VidSearch, fmt_ts
from .remote import is_url


def videos_in(path: str) -> List[str]:
    """The videos `VidSearch.add_path` would visit for `path`, in the same order."""
    if is_url(path):
        return [path]
    if os.path.isdir(path):
        found = []
        for root, _, files in os.walk(path):
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                    found.append(os.path.abspath(os.path.join(root, f)))
        return found
    if not os.path.isfile(path):
        raise SystemExit(f"File not found: {path} (check the name and extension, e.g. .mp4)")
    return [path]


def estimate(path: str, fps: float) -> Optional[dict]:
    """Duration and a frame estimate for a local video at `fps` frames per second, or None if unknown."""
    import cv2

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return None
        count, rate = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if not (count > 0 and rate > 0):
        return None
    last = (count - 1) / rate  # time of the last frame; one frame is kept at 0 s and then every 1/fps s
    return {"seconds": count / rate, "frames": math.floor(last * fps + 1e-6) + 1}


def plan(path: str, fps: float, existing: Optional[VidSearch] = None) -> dict:
    """What indexing `path` would do: the videos to index (with estimates) and, given the
    `existing` index of an incremental run, the ones skipped as already indexed and unchanged."""
    todo, skipped = [], []
    for video in videos_in(path):
        if existing is not None and existing._already_indexed(video):
            skipped.append(video)
        else:
            todo.append({"video": video, **({} if is_url(video) else (estimate(video, fps) or {}))})
    return {"index": todo, "skip": skipped, "fps": fps}


def dry_run(path: str, out: str, fps: float, incremental: bool) -> dict:
    """Print the plan for `vidsearch index PATH --dry-run`. Nothing is written to `out`."""
    existing = None
    if incremental and os.path.exists(os.path.join(out, "config.json")):
        existing = VidSearch.load(out, load_encoder=False)
        fps = existing.fps  # the saved settings are reused, as in a real incremental run
    result = plan(path, fps, existing)
    todo = result["index"]
    known = [v["frames"] for v in todo if "frames" in v]
    total = f"about {sum(known)} frames" if len(known) == len(todo) else f"at least {sum(known)} frames"
    print(f"would index {len(todo)} video(s), {total} at {fps:g} fps:")
    for v in todo:
        frames = f"~{v['frames']}" if "frames" in v else "?"
        length = fmt_ts(v["seconds"]) if "seconds" in v else "?"
        print(f"  {frames:>8} frames  {length:>8}  {v['video']}")
    if result["skip"]:
        print(f"would skip {len(result['skip'])} video(s), already indexed and unchanged:")
        for video in result["skip"]:
            print(f"  {video}")
    print(f"dry run: nothing was written to {out}")
    return result
