import math
from fractions import Fraction
from typing import Iterator, Tuple

from PIL import Image

from ..registry import register_extractor
from .base import AudioOnlyMedia, Extractor


@register_extractor("pyav")
class PyAVExtractor(Extractor):
    """Sample video by presentation time, seeking across sparse intervals."""

    def __init__(self, fps: float = 1.0):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
        try:
            import av
        except ImportError:
            raise SystemExit("Install vidsearch[pyav] to use the pyav extractor") from None
        self.av = av
        self.interval = 1 / Fraction(str(fps))

    def frames(self, path: str) -> Iterator[Tuple[float, Image.Image]]:
        """Yield RGB frames and timestamps in seconds from the first frame."""
        origin = None
        target = 0
        try:
            # If a seek fails or overshoots, reopen and finish sequentially from
            # the pending target. Previously yielded frames stay yielded once.
            for allow_seek in (True, False):
                with self.av.open(path) as container:
                    if not container.streams.video:
                        if container.streams.audio:
                            raise AudioOnlyMedia(
                                f"Audio-only file has no video frames: {path} (use --transcribe to index speech)"
                            )
                        raise SystemExit(f"No video stream: {path}")
                    stream = container.streams.video[0]
                    can_seek = allow_seek and "mov" in container.format.name.split(",") and stream.duration is not None
                    end = None
                    if stream.start_time is not None and stream.duration is not None:
                        end = (stream.start_time + stream.duration) * stream.time_base
                    previous_key = None
                    key_gap = 0
                    after_seek = False
                    decoder = container.decode(stream)
                    while True:
                        frame = next(decoder, None)
                        if frame is None:
                            if after_seek:
                                break
                            return
                        if frame.pts is None:
                            continue
                        timestamp = frame.pts * frame.time_base
                        if origin is None:
                            origin = timestamp
                        elapsed = timestamp - origin
                        if after_seek and elapsed > target:
                            break
                        after_seek = False
                        if frame.key_frame:
                            if previous_key is not None:
                                key_gap = max(key_gap, timestamp - previous_key)
                            previous_key = timestamp
                        if elapsed < target:
                            continue
                        yield float(elapsed), frame.to_image()
                        target = (elapsed // self.interval + 1) * self.interval
                        if not (can_seek and key_gap and target - elapsed >= key_gap
                                and end is not None and origin + target < end):
                            continue
                        try:
                            container.seek(int((origin + target) / stream.time_base), stream=stream, backward=True)
                        except (OSError, self.av.error.FFmpegError):
                            break
                        decoder = container.decode(stream)
                        previous_key = None
                        after_seek = True
        except (OSError, self.av.error.FFmpegError) as exc:
            raise SystemExit(f"Could not read video: {path} ({exc})") from None
