from contextlib import contextmanager
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from vidsearch.registry import EXTRACTORS, get

av = pytest.importorskip("av")


@pytest.mark.parametrize(("fps", "selected"), [(1, [0, 2, 4]), (4, [0, 1, 2, 3, 4])])
def test_variable_frame_times(tmp_path, fps, selected):
    path = tmp_path / "irregular.mkv"
    pts = [500, 800, 1530, 1900, 2600]
    with av.open(str(path), "w") as out:
        stream = out.add_stream("ffv1", rate=25)
        stream.width = stream.height = 16
        stream.pix_fmt = "gray"
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, tick in enumerate(pts):
            frame = av.VideoFrame.from_ndarray(np.full((16, 16), i * 40, dtype="uint8"), format="gray")
            frame.pts = tick
            frame.time_base = Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())

    frames = list(get(EXTRACTORS, "pyav", fps=fps).frames(str(path)))
    assert [t for t, _ in frames] == pytest.approx([(pts[i] - pts[0]) / 1000 for i in selected])
    assert [image.getpixel((0, 0)) for _, image in frames] == [(i * 40,) * 3 for i in selected]


@pytest.mark.parametrize(("container_format", "fps", "seek_mode"), [
    ("mpegts", 1, "none"), ("mpegts", 0.5, "none"), ("mp4", 1, "none"), ("mp4", 0.5, "normal"),
    ("mp4", 0.5, "overshoot"), ("mp4", 0.5, "error"),
])
def test_b_frames_match_sequential_decode_through_eof(tmp_path, monkeypatch, container_format, fps, seek_mode):
    path = tmp_path / ("clip.ts" if container_format == "mpegts" else "clip.mp4")
    with av.open(str(path), "w", format=container_format) as out:
        stream = out.add_stream("libx264", rate=10)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.options = {"x264-params": "keyint=12:min-keyint=12:scenecut=0:bframes=2:b-adapt=0"}
        for i in range(55):
            pixels = np.full((32, 32, 3), i * 4, dtype="uint8")
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            out.mux(stream.encode(frame))
        out.mux(stream.encode())

    with av.open(str(path)) as source:
        decoded = [(f.pts * f.time_base, f.to_image().tobytes()) for f in source.decode(video=0)]
    origin = decoded[0][0]
    expected = []
    for tick in range(0, 6, int(1 / fps)):
        timestamp, pixels = next(item for item in decoded if item[0] - origin >= tick)
        expected.append((float(timestamp - origin), pixels))

    seek_calls = []
    original_open = av.open

    @contextmanager
    def observed_open(path):
        with original_open(path) as source:
            def seek(offset, **kwargs):
                seek_calls.append(offset)
                if seek_mode == "error":
                    raise OSError("seek unavailable")
                if seek_mode == "overshoot":
                    offset = kwargs["stream"].duration - 1
                source.seek(offset, **kwargs)

            yield SimpleNamespace(streams=source.streams, format=source.format, decode=source.decode, seek=seek)

    monkeypatch.setattr(av, "open", observed_open)
    actual = [(t, image.tobytes()) for t, image in get(EXTRACTORS, "pyav", fps=fps).frames(str(path))]
    assert [t for t, _ in actual] == [t for t, _ in expected]
    assert [pixels for _, pixels in actual] == [pixels for _, pixels in expected]
    assert bool(seek_calls) == (seek_mode != "none")
