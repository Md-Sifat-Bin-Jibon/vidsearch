import math
import os
from fractions import Fraction
from typing import Iterator, Tuple

from PIL import Image

from ..registry import register_extractor
from .base import Extractor


@register_extractor("keyframes")
class KeyframeExtractor(Extractor):
    """Decode only keyframes (I-frames) with PyAV, so long videos index much faster.

    `fps` caps how many frames are kept: a keyframe less than 1/fps seconds after the last kept one is skipped.
    Videos with sparse keyframes yield fewer frames than `fps` would suggest. Install: pip install "vidsearch[pyav]".
    """

    def __init__(self, fps: float = 1.0):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
        try:
            import av
        except ImportError:
            raise SystemExit('The keyframes extractor needs PyAV: pip install "vidsearch[pyav]"') from None
        self.av = av
        self.min_gap = 1 / Fraction(str(fps))

    def frames(self, path: str) -> Iterator[Tuple[float, Image.Image]]:
        """Yield RGB keyframes and their timestamps in seconds from the start of the video stream."""
        if not os.path.isfile(path):
            raise SystemExit(f"File not found: {path} (check the name and extension, e.g. .mp4)")
        try:
            with self.av.open(path) as container:
                if not container.streams.video:
                    raise SystemExit(f"No video stream: {path}")
                stream = container.streams.video[0]
                stream.codec_context.skip_frame = "NONKEY"  # the decoder drops every frame that is not a keyframe
                origin = (
                    stream.start_time * stream.time_base
                    if stream.start_time is not None and stream.time_base is not None
                    else None
                )
                last = None
                for frame in container.decode(stream):
                    if frame.pts is None or frame.time_base is None:
                        continue
                    timestamp = frame.pts * frame.time_base
                    if origin is None:
                        origin = timestamp
                    elapsed = max(float(timestamp) - float(origin), 0.0)
                    if last is not None and elapsed - last < self.min_gap:
                        continue
                    last = elapsed
                    yield float(elapsed), frame.to_image()
        except (OSError, self.av.error.FFmpegError) as exc:
            raise SystemExit(f"Could not read video: {path} ({exc})") from None
