"""Tests for the keyframes extractor (issue #50). Videos are generated with PyAV, so the tests run offline."""
from fractions import Fraction

import numpy as np
import pytest

from vidsearch.registry import EXTRACTORS, get

av = pytest.importorskip("av")


def _write_x264(path, n_frames=55, rate=10, keyint=12, container_format=None):
    """Write a gray ramp video with a keyframe every `keyint` frames and B-frames in between."""
    with av.open(str(path), "w", format=container_format) as out:
        stream = out.add_stream("libx264", rate=rate)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.options = {"x264-params": f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=2:b-adapt=0"}
        for i in range(n_frames):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 4, dtype="uint8"), "rgb24")))
        out.mux(stream.encode())


def _keyframes_by_full_decode(path):
    """(seconds from stream start, image bytes) of every keyframe, found by decoding every frame."""
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        origin = stream.start_time * stream.time_base
        return [
            (float(f.pts * f.time_base - origin), f.to_image().tobytes())
            for f in source.decode(stream)
            if f.key_frame
        ]


@pytest.mark.parametrize("container_format", ["mp4", "mpegts", "matroska"])
def test_yields_exactly_the_keyframes(tmp_path, container_format):
    path = tmp_path / "clip.bin"
    _write_x264(path, container_format=container_format)
    expected = _keyframes_by_full_decode(path)
    assert len(expected) == 5  # frames 0, 12, 24, 36, 48 at 10 fps

    actual = [(t, image.tobytes()) for t, image in get(EXTRACTORS, "keyframes", fps=1).frames(str(path))]

    assert [t for t, _ in actual] == pytest.approx([t for t, _ in expected])
    assert [pixels for _, pixels in actual] == [pixels for _, pixels in expected]


def test_fps_caps_how_many_keyframes_are_kept(tmp_path):
    path = tmp_path / "clip.mp4"
    _write_x264(path)  # keyframes at 0, 1.2, 2.4, 3.6, 4.8 s
    times = [t for t, _ in get(EXTRACTORS, "keyframes", fps=0.5).frames(str(path))]
    assert times == pytest.approx([0.0, 2.4, 4.8])


def test_intra_only_video_is_capped_by_fps(tmp_path):
    """In an intra-only codec every frame is a keyframe, so fps is what keeps the frame count down."""
    path = tmp_path / "intra.mkv"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("ffv1", rate=10)
        stream.width = stream.height = 16
        stream.pix_fmt = "gray"
        stream.codec_context.time_base = Fraction(1, 10)
        for i in range(30):
            frame = av.VideoFrame.from_ndarray(np.full((16, 16), i * 8, dtype="uint8"), format="gray")
            frame.pts, frame.time_base = i, Fraction(1, 10)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())

    frames = list(get(EXTRACTORS, "keyframes", fps=1).frames(str(path)))
    assert [t for t, _ in frames] == pytest.approx([0.0, 1.0, 2.0])
    assert [image.getpixel((0, 0)) for _, image in frames] == [(0,) * 3, (80,) * 3, (160,) * 3]


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_rejects_bad_fps(fps):
    with pytest.raises(ValueError, match="fps"):
        get(EXTRACTORS, "keyframes", fps=fps)


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(SystemExit, match="File not found"):
        list(get(EXTRACTORS, "keyframes").frames(str(tmp_path / "nope.mp4")))


def test_unreadable_file_is_a_clear_error(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(SystemExit, match="Could not read video"):
        list(get(EXTRACTORS, "keyframes").frames(str(path)))
