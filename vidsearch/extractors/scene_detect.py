import math
import os
from fractions import Fraction
from typing import Iterator, List, Tuple

import cv2
from PIL import Image

from ..registry import register_extractor
from .base import Extractor
from .fixed_fps import _rotation_of, upright

# Timestamps closer than this to the minimum gap count as reaching it (containers store milliseconds).
_TOLERANCE = 1e-3


def middle_frames(scenes) -> List[int]:
    """Frame index in the middle of each (start, end) scene; `end` is exclusive, as PySceneDetect reports it."""
    middles = set()
    for start, end in scenes:
        first, stop = start.frame_num, end.frame_num  # an attribute in scenedetect 0.6, a property in 0.7
        if stop > first:
            middles.add(first + (stop - first) // 2)
    return sorted(middles)


@register_extractor("scene")
class SceneExtractor(Extractor):
    """Yield one frame per scene, found by PySceneDetect's content-aware cut detector.
    
    A video without cuts is one scene, so it always yields a frame. `fps` caps how close kept frames
    can be: a scene less than 1/fps seconds after the last kept frame is skipped, which thins out fast
    montages. Install: pip install "vidsearch[scene]".
    """

    def __init__(self, fps: float = 1.0):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
        try:
            import scenedetect
        except ImportError:
            raise SystemExit('The scene extractor needs PySceneDetect: pip install "vidsearch[scene]"') from None
        self.scenedetect = scenedetect
        self.min_gap = float(1 / Fraction(str(fps)))

    def frames(self, path: str) -> Iterator[Tuple[float, Image.Image]]:
        """Yield (seconds from the first frame, RGB image) for the middle frame of every detected scene."""
        if not os.path.isfile(path):
            raise SystemExit(f"File not found: {path} (check the name and extension, e.g. .mp4)")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise SystemExit(f"Could not open video: {path}")
        try:
            try:
                scenes = self.scenedetect.detect(path, self.scenedetect.ContentDetector(), start_in_scene=True)
            except Exception as exc:  # PySceneDetect raises its own types for unreadable or truncated videos
                raise SystemExit(f"Could not read video: {path} ({exc})") from None
            yield from self._read(cap, middle_frames(scenes))
        finally:
            cap.release()

    def _read(self, cap, targets: List[int]) -> Iterator[Tuple[float, Image.Image]]:
        """Decode frames in order, converting only the target indices (sequential reads avoid inexact seeking).

        Timestamps come from the decoder like in fixed_fps, so variable-frame-rate videos get the same t
        whichever extractor indexed them; without usable timestamps, frame number / CAP_PROP_FPS is used.
        """
        orientation = _rotation_of(cap)
        rate = cap.get(cv2.CAP_PROP_FPS) or 30
        origin = previous = last = None
        use_index = False
        pending = iter(targets)
        target = next(pending, None)
        i = 0
        while target is not None and cap.grab():
            msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not use_index and (not math.isfinite(msec) or (previous is not None and msec <= previous)):
                use_index = True  # timestamps missing or not increasing: fall back to frame number / rate
            previous = msec
            if use_index:
                t = i / rate
            else:
                if origin is None:
                    origin = msec
                t = (msec - origin) / 1000
            if i == target:
                ok, frame = cap.retrieve()
                if ok and (last is None or t - last + _TOLERANCE >= self.min_gap):
                    last = t
                    yield t, Image.fromarray(cv2.cvtColor(upright(frame, orientation), cv2.COLOR_BGR2RGB))
                target = next(pending, None)
            i += 1
