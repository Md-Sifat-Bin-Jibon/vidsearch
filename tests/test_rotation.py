"""Rotated phone videos must come out upright before encoding (issue #111)."""
import cv2
import numpy as np

import vidsearch.extractors.fixed_fps as ff
from vidsearch.extractors.fixed_fps import FixedFPS, _rotation_of, upright


def _raw_frame():
    """4x2 frame with a distinct pixel in each corner, so every rotation is distinguishable."""
    f = np.zeros((4, 2, 3), dtype=np.uint8)
    f[0, 0] = 60
    f[0, 1] = 120
    f[3, 0] = 180
    f[3, 1] = 240
    return f


def test_upright_leaves_unrotated_frames_alone():
    f = _raw_frame()
    assert upright(f, 0) is f
    assert upright(f, None) is f


def test_upright_rotates_90_clockwise():
    out = upright(_raw_frame(), 90)
    assert out.shape == (2, 4, 3)  # portrait: height and width swapped
    assert (out[0, -1] == 60).all()  # top-left corner moves to the top-right corner


def test_upright_rotates_180():
    out = upright(_raw_frame(), 180)
    assert out.shape == (4, 2, 3)
    assert (out[-1, -1] == 60).all()  # top-left corner moves to the bottom-right corner


def test_upright_rotates_270_counterclockwise():
    out = upright(_raw_frame(), 270)
    assert out.shape == (2, 4, 3)
    assert (out[-1, 0] == 60).all()  # top-left corner moves to the bottom-left corner


def test_upright_normalizes_negative_and_overfull_tags():
    f = _raw_frame()
    assert (upright(f, -90) == upright(f, 270)).all()
    assert (upright(f, 450) == upright(f, 90)).all()


def test_fixed_fps_uprights_a_90_tagged_video(monkeypatch, tmp_path):
    video = tmp_path / "phone.mp4"
    video.write_bytes(b"junk")  # never really opened; the capture below is faked
    raw = _raw_frame()
    monkeypatch.setattr(ff.cv2, "VideoCapture", lambda path: _FakeCap(raw, meta=90))

    t, img = list(FixedFPS(fps=1.0).frames(str(video)))[0]

    out = np.asarray(img)
    assert t == 0.0
    assert out.shape == (2, 4, 3)  # upright portrait frame
    assert (out[0, -1] == raw[0, 0]).all()  # top-left corner now top-right


def test_fixed_fps_uprights_a_270_tagged_video(monkeypatch, tmp_path):
    video = tmp_path / "phone.mp4"
    video.write_bytes(b"junk")
    raw = _raw_frame()
    monkeypatch.setattr(ff.cv2, "VideoCapture", lambda path: _FakeCap(raw, meta=270))

    _, img = list(FixedFPS(fps=1.0).frames(str(video)))[0]

    out = np.asarray(img)
    assert out.shape == (2, 4, 3)
    assert (out[-1, 0] == raw[0, 0]).all()  # top-left corner now bottom-left


class _FakeCap:
    """Stands in for cv2.VideoCapture: reports a rotation tag and yields one raw frame."""

    def __init__(self, raw, meta=90):
        self._frame, self._meta, self._auto = raw, meta, 1.0

    def isOpened(self):
        return True

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_ORIENTATION_AUTO:
            self._auto = value
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 2.0
        if prop == cv2.CAP_PROP_ORIENTATION_AUTO:
            return self._auto
        if prop == cv2.CAP_PROP_ORIENTATION_META:
            return self._meta
        return 0.0

    def read(self):
        if self._frame is not None:
            frame, self._frame = self._frame, None
            return True, frame
        return False, None

    def release(self):
        pass


def test_rotation_ignored_when_opencv_lacks_the_properties(monkeypatch):
    """Older OpenCV builds have no orientation properties: behave exactly as before."""

    class _OldOpenCV:  # a cv2 module without CAP_PROP_ORIENTATION_*
        CAP_PROP_FPS = 5
        error = RuntimeError

    monkeypatch.setattr(ff, "cv2", _OldOpenCV)
    assert _rotation_of(object()) == 0


def test_rotation_ignored_when_backend_still_auto_rotates():
    class _StubbornCap(_FakeCap):
        def get(self, prop):
            if prop == cv2.CAP_PROP_ORIENTATION_AUTO:
                return 1.0  # pretends the switch did not take effect
            return super().get(prop)

    assert _rotation_of(_StubbornCap(None)) == 0  # frames arrive rotated already


def test_rotation_ignored_when_backend_errors():
    class _RaisingCap(_FakeCap):
        def set(self, prop, value):
            raise cv2.error("unsupported property")

    assert _rotation_of(_RaisingCap(None)) == 0
