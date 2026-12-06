"""fixed_fps must use real frame timestamps, so variable-frame-rate videos get correct times (issue #110)."""
from fractions import Fraction

import cv2
import numpy as np
import pytest

from vidsearch.extractors import fixed_fps
from vidsearch.registry import EXTRACTORS, get

# Like a phone recording that drops to 5 fps in low light: 4 s at 30 fps, 4 s at 5 fps, then 2 s at 60 fps.
VFR_PTS_MS = (
    [round(i * 1000 / 30) for i in range(120)]
    + [4000 + i * 200 for i in range(20)]
    + [8000 + round(i * 1000 / 60) for i in range(120)]
)


def _shade(i):
    """Gray level that identifies frame i (stays apart from its neighbours after lossy encoding)."""
    return (i * 37) % 200 + 20


def _write_vfr(path, container_format):
    av = pytest.importorskip("av")
    with av.open(str(path), "w", format=container_format) as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.options = {"x264-params": "keyint=30:bframes=2"}
        for i, pts in enumerate(VFR_PTS_MS):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), _shade(i), dtype="uint8"), format="rgb24")
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())


@pytest.mark.parametrize("container_format,suffix", [("mp4", ".mp4"), ("matroska", ".mkv"), ("mpegts", ".ts")])
def test_vfr_video_gets_real_timestamps(tmp_path, container_format, suffix):
    path = tmp_path / f"phone{suffix}"
    _write_vfr(path, container_format)

    frames = list(get(EXTRACTORS, "fixed_fps", fps=1).frames(str(path)))

    # One frame per second of real time; frame numbers 120 + 5k are the 5 fps part, 140 + 60k the 60 fps part.
    assert [t for t, _ in frames] == pytest.approx([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], abs=1e-3)
    expected = [0, 30, 60, 90, 120, 125, 130, 135, 140, 200]
    assert [image.getpixel((32, 24))[0] for _, image in frames] == pytest.approx(
        [_shade(i) for i in expected], abs=6
    )


def test_constant_frame_rate_output_is_unchanged(tmp_path):
    path = str(tmp_path / "cfr.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(35):
        out.write(np.full((48, 64, 3), _shade(i), dtype="uint8"))
    out.release()

    frames = list(get(EXTRACTORS, "fixed_fps", fps=1).frames(path))

    assert [t for t, _ in frames] == pytest.approx([0.0, 1.0, 2.0, 3.0])
    assert [image.getpixel((32, 24))[0] for _, image in frames] == pytest.approx(
        [_shade(i) for i in (0, 10, 20, 30)], abs=6
    )


class _NoTimestampCapture:
    """Stand-in for a backend that reports 0 ms for every frame: 30 frames at 10 fps."""

    def __init__(self, path):
        self.i = 0

    def isOpened(self):
        return True

    def read(self):
        if self.i >= 30:
            return False, None
        self.i += 1
        return True, np.zeros((4, 4, 3), dtype="uint8")

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: 10.0, cv2.CAP_PROP_POS_MSEC: 0.0}.get(prop, 0.0)

    def release(self):
        pass


def test_falls_back_to_frame_number_when_timestamps_are_missing(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"")
    monkeypatch.setattr(fixed_fps.cv2, "VideoCapture", _NoTimestampCapture)

    times = [t for t, _ in get(EXTRACTORS, "fixed_fps", fps=1).frames(str(path))]

    assert times == pytest.approx([0.0, 1.0, 2.0])
