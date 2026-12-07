import math
import os

import cv2
from PIL import Image

from ..registry import register_extractor
from .base import Extractor

# Timestamps closer than this to a sampling target count as reaching it (containers store milliseconds).
_TOLERANCE = 1e-3


def upright(frame, orientation: int):
    """Rotate a raw decoded frame so it displays upright.

    Portrait phone videos are stored landscape with a rotation tag (90/180/270) in
    the container metadata. Players apply the tag automatically, OpenCV does not
    once its own auto-rotation is switched off; the mapping below mirrors exactly
    what OpenCV's auto-rotation does for the same tag value.
    """
    rot = int(orientation or 0) % 360
    if rot == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def _rotation_of(cap) -> int:
    """Rotation tag of an opened capture, or 0 when it cannot be trusted.

    OpenCV >= 4.5.2 can report the tag (CAP_PROP_ORIENTATION_META). We switch off
    its auto-rotation and rotate frames ourselves; on builds or backends without
    the property (or when the backend ignores the switch and rotates frames on
    its own) we leave the frames untouched, like previous versions did.
    """
    if not (hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO") and hasattr(cv2, "CAP_PROP_ORIENTATION_META")):
        return 0
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO):  # backend still auto-rotates; nothing to do
            return 0
        return int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
    except (cv2.error, AttributeError):  # odd backend or minimal capture without set()
        return 0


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
        orientation = _rotation_of(cap)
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
                yield t, Image.fromarray(cv2.cvtColor(upright(frame, orientation), cv2.COLOR_BGR2RGB))
                target = (math.floor((t + _TOLERANCE) / interval) + 1) * interval
            i += 1
        cap.release()
