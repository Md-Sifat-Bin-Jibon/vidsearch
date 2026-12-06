import math
import os

import cv2
from PIL import Image

from ..registry import register_extractor
from .base import Extractor

# Timestamps closer than this to a sampling target count as reaching it (containers store milliseconds).
_TOLERANCE = 1e-3


@register_extractor("fixed_fps")
class FixedFPS(Extractor):
    """Sample about `fps` frames per second with OpenCV, using each frame's own timestamp.

    Timestamps come from the decoder (CAP_PROP_POS_MSEC), so variable-frame-rate videos, such as phone recordings,
    get correct times. If the backend reports no usable timestamps, frame number / CAP_PROP_FPS is used instead.
    """

    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        """Yield (seconds from the first frame, RGB image) for the first frame at or after each 1/fps interval."""
        if not os.path.isfile(path):
            raise SystemExit(f"File not found: {path} (check the name and extension, e.g. .mp4)")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise SystemExit(f"Could not open video: {path}")
        rate = cap.get(cv2.CAP_PROP_FPS) or 30
        interval = 1 / self.fps
        origin = previous = None
        use_index = False
        target = 0.0
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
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
            if t + _TOLERANCE >= target:
                yield t, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                target = (math.floor((t + _TOLERANCE) / interval) + 1) * interval
            i += 1
        cap.release()
