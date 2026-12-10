import os
import sys
import types

import cv2
import numpy as np
import pytest

from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.registry import ENCODERS, EXTRACTORS, get

FPS = 10
# BGR colours whose cuts change brightness or saturation, like real shot changes.
# (Only red/green/blue swaps only change hue and score below ContentDetector's threshold.)
BLACK, WHITE, RED = (0, 0, 0), (255, 255, 255), (0, 0, 255)


def _make_video(path, colors, frames_per_color=20, size=(64, 64)):
    """Write an MJPG .avi with `frames_per_color` frames of each solid BGR colour, at FPS."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, size)
    try:
        assert writer.isOpened(), "OpenCV could not create the MJPG test video"
        for color in colors:
            for _ in range(frames_per_color):
                writer.write(np.full((size[1], size[0], 3), color, dtype=np.uint8))
    finally:
        writer.release()
    return str(path)


def _rgb(image):
    """Mean RGB colour of a PIL image, rounded (MJPG is lossy)."""
    return tuple(int(round(c)) for c in np.asarray(image).reshape(-1, 3).mean(axis=0))


def _close(rgb, bgr, tol=30):
    return all(abs(a - b) <= tol for a, b in zip(rgb, bgr[::-1]))


# Timecode classes to simulate scenedetect 0.6 and 0.7, which differ in how they expose the frame number.

class _Timecode07:
    """Timecode as in scenedetect >= 0.7: `frame_num` property; the 0.6 getter is deprecated."""

    def __init__(self, frame):
        self.frame_num = frame

    def get_frames(self):
        raise AssertionError("get_frames() is deprecated in scenedetect 0.7; use .frame_num")


class _Timecode06:
    """Timecode as in scenedetect 0.6 (still used on Python 3.9): `frame_num` is a plain attribute."""

    def __init__(self, frame):
        self.frame_num = frame

    def get_frames(self):
        raise AssertionError("use .frame_num: it works on scenedetect 0.6 and 0.7, get_frames() warns on 0.7")


@pytest.fixture
def fake_scenedetect(monkeypatch):
    """Install a fake scenedetect module; call it with the cut frames and the video's frame count.

    Like the real detect(): scenes are (start, end) timecodes with an exclusive end, and a video
    without cuts gives no scenes unless start_in_scene=True, which makes it one whole-video scene.
    """

    def install(cuts, total, timecode=_Timecode07, error=None):
        calls = []

        class ContentDetector:
            pass

        def detect(video_path, detector, start_in_scene=False, **kw):
            calls.append({"path": video_path, "detector": detector, "start_in_scene": start_in_scene, **kw})
            if error is not None:
                raise error
            bounds = [0, *cuts, total] if (cuts or start_in_scene) else []
            return [(timecode(a), timecode(b)) for a, b in zip(bounds, bounds[1:])]

        module = types.ModuleType("scenedetect")
        module.ContentDetector = ContentDetector
        module.detect = detect
        module.calls = calls
        monkeypatch.setitem(sys.modules, "scenedetect", module)
        return module
    
    return install

# Tests for the scene-change extractor (issue #1).

@pytest.mark.parametrize("timecode", [_Timecode07, _Timecode06], ids=["scenedetect-0.7", "scenedetect-0.6"])
def test_yields_the_middle_frame_of_each_scene(tmp_path, fake_scenedetect, timecode):
    video = _make_video(tmp_path / "clip.avi", [BLACK, WHITE, RED])  # cuts at frames 20 and 40
    fake = fake_scenedetect(cuts=[20, 40], total=60, timecode=timecode)

    frames = list(get(EXTRACTORS, "scene", fps=1).frames(video))

    assert [t for t, _ in frames] == pytest.approx([1.0, 3.0, 5.0], abs=0.02)  # frames 10, 30, 50
    colors = [_rgb(image) for _, image in frames]
    assert all(_close(rgb, bgr) for rgb, bgr in zip(colors, [BLACK, WHITE, RED])), colors
    assert [call["path"] for call in fake.calls] == [video]
    assert isinstance(fake.calls[0]["detector"], fake.ContentDetector)


def test_video_without_cuts_yields_one_frame(tmp_path, fake_scenedetect):
    video = _make_video(tmp_path / "static.avi", [WHITE], frames_per_color=30)
    fake = fake_scenedetect(cuts=[], total=30)

    frames = list(get(EXTRACTORS, "scene", fps=1).frames(video))

    assert fake.calls[0]["start_in_scene"] is True  # so a cut-free video is one scene, not zero
    assert [t for t, _ in frames] == pytest.approx([1.5], abs=0.02)
    assert _close(_rgb(frames[0][1]), WHITE)


@pytest.mark.parametrize(
    "fps, expected",
    [
        (1, [0.2, 1.6, 3.2, 4.4]),  # 0.6 s is only 0.4 s after the kept 0.2 s frame, so it is dropped
        (4, [0.2, 0.6, 1.6, 3.2, 4.4]),  # every gap is at least 0.25 s
    ],
)
def test_fps_caps_how_close_kept_frames_can_be(tmp_path, fake_scenedetect, fps, expected):
    video = _make_video(tmp_path / "montage.avi", [BLACK, WHITE, RED, WHITE, BLACK, RED], frames_per_color=8)
    fake_scenedetect(cuts=[4, 8, 24, 40], total=48)  # middles: frames 2, 6, 16, 32, 44

    times = [t for t, _ in get(EXTRACTORS, "scene", fps=fps).frames(video)]

    assert times == pytest.approx(expected, abs=0.02)


def test_rotation_tag_is_applied(tmp_path, fake_scenedetect, monkeypatch):
    from vidsearch.extractors import scene_detect

    video = _make_video(tmp_path / "phone.avi", [WHITE], frames_per_color=10, size=(64, 32))
    fake_scenedetect(cuts=[], total=10)
    monkeypatch.setattr(scene_detect, "_rotation_of", lambda cap: 90)

    (_, image), = get(EXTRACTORS, "scene", fps=1).frames(video)

    assert image.size == (32, 64)  # stored landscape, yielded portrait


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_rejects_bad_fps(fake_scenedetect, fps):
    fake_scenedetect(cuts=[], total=1)
    with pytest.raises(ValueError, match="fps"):
        get(EXTRACTORS, "scene", fps=fps)


def test_missing_scenedetect_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "scenedetect", None)  # makes `import scenedetect` fail
    with pytest.raises(SystemExit, match=r"vidsearch\[scene\]"):
        get(EXTRACTORS, "scene", fps=1)


def test_missing_file_is_a_clear_error(tmp_path, fake_scenedetect):
    fake = fake_scenedetect(cuts=[], total=1)
    with pytest.raises(SystemExit, match="File not found"):
        list(get(EXTRACTORS, "scene", fps=1).frames(str(tmp_path / "nope.mp4")))
    assert fake.calls == []


def test_unopenable_file_is_a_clear_error(tmp_path, fake_scenedetect):
    path = tmp_path / "broken.avi"
    path.write_bytes(b"not a video")
    fake = fake_scenedetect(cuts=[], total=1)
    with pytest.raises(SystemExit, match="Could not open video"):
        list(get(EXTRACTORS, "scene", fps=1).frames(str(path)))
    assert fake.calls == []  # checked before the (slow) detection pass


def test_detection_failure_is_a_clear_error(tmp_path, fake_scenedetect):
    video = _make_video(tmp_path / "clip.avi", [BLACK, WHITE])
    fake_scenedetect(cuts=[], total=40, error=RuntimeError("decoder exploded"))
    with pytest.raises(SystemExit, match=r"Could not read video: .*decoder exploded"):
        list(get(EXTRACTORS, "scene", fps=1).frames(video))


class _BrightnessEncoder(Encoder):
    """Offline stand-in for SigLIP: a frame's vector is its normalized mean colour (+1 so black is not zero)."""

    dim = 3

    def encode_images(self, images):
        vecs = np.stack([np.asarray(im, dtype=np.float32).reshape(-1, 3).mean(axis=0) + 1 for im in images])
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def encode_text(self, texts):
        return np.ones((len(texts), 3), dtype=np.float32) / np.sqrt(3)


def test_indexes_one_frame_per_scene_through_vidsearch(tmp_path, fake_scenedetect, monkeypatch):
    monkeypatch.setitem(ENCODERS, "test-scene-brightness", _BrightnessEncoder)
    video = _make_video(tmp_path / "clip.avi", [BLACK, WHITE, RED])
    fake_scenedetect(cuts=[20, 40], total=60)

    vs = VidSearch(encoder="test-scene-brightness", extractor="scene")
    assert vs.add_path(video) == 3

    metas = vs.index.metas
    assert [m["video"] for m in metas] == [video] * 3
    assert [m["t"] for m in metas] == pytest.approx([1.0, 3.0, 5.0], abs=0.02)
    vs.save(str(tmp_path / "db"))
    assert VidSearch.load(str(tmp_path / "db"), load_encoder=False).extractor_name == "scene"


# With the real PySceneDetect: skipped where it is not installed (as in CI), run locally.

def test_real_scenedetect_finds_each_cut(tmp_path):
    pytest.importorskip("scenedetect")
    video = _make_video(tmp_path / "clip.avi", [BLACK, WHITE, RED])

    frames = list(get(EXTRACTORS, "scene", fps=1).frames(video))

    assert [t for t, _ in frames] == pytest.approx([1.0, 3.0, 5.0], abs=0.02)
    colors = [_rgb(image) for _, image in frames]
    assert all(_close(rgb, bgr) for rgb, bgr in zip(colors, [BLACK, WHITE, RED])), colors


def test_real_scenedetect_video_without_cuts_yields_one_frame(tmp_path):
    pytest.importorskip("scenedetect")
    video = _make_video(tmp_path / "static.avi", [WHITE], frames_per_color=30)

    assert [t for t, _ in get(EXTRACTORS, "scene", fps=1).frames(video)] == pytest.approx([1.5], abs=0.02)


def _index_files(db):
    return (db / "vectors.npy").read_bytes(), (db / "metas.json").read_text()


def test_real_scenedetect_workers_match_serial(tmp_path, monkeypatch, capsys):
    # Worker processes import the real scenedetect (a fake cannot cross the process boundary).
    from vidsearch.cli import main

    pytest.importorskip("scenedetect")
    monkeypatch.setitem(ENCODERS, "test-scene-brightness", _BrightnessEncoder)
    folder = tmp_path / "videos"
    folder.mkdir()
    _make_video(folder / "a.avi", [BLACK, WHITE, RED])
    _make_video(folder / "b.avi", [RED, BLACK])
    common = ["--encoder", "test-scene-brightness", "--extractor", "scene"]

    main(["index", str(folder), "-o", str(tmp_path / "serial"), *common])
    main(["index", str(folder), "-o", str(tmp_path / "parallel"), "--workers", "2", *common])

    assert "could not be fully indexed" not in capsys.readouterr().err  # a failing video must not pass unnoticed
    assert _index_files(tmp_path / "parallel") == _index_files(tmp_path / "serial")
    metas = VidSearch.load(str(tmp_path / "serial"), load_encoder=False).index.metas
    assert [(os.path.basename(m["video"]), round(m["t"], 1)) for m in metas] == [
        ("a.avi", 1.0), 
        ("a.avi", 3.0), 
        ("a.avi", 5.0), 
        ("b.avi", 1.0), 
        ("b.avi", 3.0)
    ]
