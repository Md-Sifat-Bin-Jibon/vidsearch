"""--workers N decodes videos in parallel while results stay identical to serial (issue #101)."""
import json
import multiprocessing
import weakref
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from vidsearch.cli import main
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.registry import ENCODERS, OCRS, TRANSCRIBERS

COLORS = {"blue": (255, 0, 0), "red": (0, 0, 255), "green": (0, 255, 0)}


class _ColorEncoder(Encoder):
    """Deterministic embeddings: dominant RGB channel of each frame as one-hot."""

    dim = 3
    _vectors = np.eye(3, dtype=np.float32)

    def encode_images(self, images):
        channels = [np.asarray(im).mean(axis=(0, 1)).argmax() for im in images]
        return self._vectors[channels]

    def encode_text(self, texts):
        colors = ("red", "green", "blue")
        return self._vectors[[colors.index(t) for t in texts]]


def _make_video(path, colors, seconds_per_color=1, fps=4):
    """One solid color per second, so each query color has a unique best timestamp."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 32))
    try:
        assert writer.isOpened(), "OpenCV could not create the MJPG test video"
        for color in colors:
            for _ in range(int(seconds_per_color * fps)):
                writer.write(np.full((32, 32, 3), color, dtype=np.uint8))
    finally:
        writer.release()


def _make_folder(tmp_path, broken=False):
    """Two tiny good videos; only b-red.avi contains red (and only in its first second)."""
    folder = tmp_path / "videos"
    folder.mkdir()
    _make_video(folder / "a-blue.avi", [COLORS["blue"], COLORS["green"]])
    _make_video(folder / "b-red.avi", [COLORS["red"], COLORS["blue"]])
    if broken:
        (folder / "z-broken.avi").write_text("this is not a video at all")
    return folder


def _index_files(db):
    return (Path(db) / "vectors.npy").read_bytes(), json.loads((Path(db) / "metas.json").read_text())


@pytest.fixture
def color_encoder(monkeypatch):
    monkeypatch.setitem(ENCODERS, "test-color", _ColorEncoder)


def test_parallel_run_matches_serial_and_stays_searchable(tmp_path, color_encoder, capsys):
    """One broken + two good videos: serial and parallel runs agree byte for byte."""
    folder = _make_folder(tmp_path, broken=True)
    serial, parallel = tmp_path / "db-serial", tmp_path / "db-parallel"
    main(["index", str(folder), "--encoder", "test-color", "--fps", "1", "--out", str(serial)])
    main(["index", str(folder), "--encoder", "test-color", "--fps", "1", "--out", str(parallel), "--workers", "2"])
    err = capsys.readouterr().err
    assert "skipped z-broken.avi" in err
    assert "could not be fully indexed" in err
    assert _index_files(serial) == _index_files(parallel)
    # The parallel-built index searches exactly like a serial one would.
    main(["search", "red", "--db", str(parallel), "--window", "0", "-k", "3", "--json"])
    hits = json.loads(capsys.readouterr().out)
    assert hits and Path(hits[0]["video"]).name == "b-red.avi"
    assert hits[0]["t"] == pytest.approx(0.0)  # red fills only the first second of b-red


def test_python_api_workers_matches_serial(tmp_path, color_encoder):
    folder = _make_folder(tmp_path)
    serial, parallel = tmp_path / "db-serial", tmp_path / "db-parallel"
    vs = VidSearch(encoder="test-color", extractor="fixed_fps", fps=1)
    vs.add_path(str(folder))
    vs.save(str(serial))
    vs2 = VidSearch(encoder="test-color", extractor="fixed_fps", fps=1)
    vs2.add_path(str(folder), workers=2)
    vs2.save(str(parallel))
    assert _index_files(serial) == _index_files(parallel)


class _ColorOCR:
    """Reads the frame's dominant color plus a channel handle that is on every frame."""

    def __init__(self, **kwargs):
        pass

    def read(self, image):
        return "@channel " + ("red", "green", "blue")[np.asarray(image).mean(axis=(0, 1)).argmax()]


class _NameTranscriber:
    """One speech segment naming the file, so a missing or misfiled video shows up."""

    def __init__(self, **kwargs):
        pass

    def segments(self, path):
        yield 0.0, 1.0, f"speech from {Path(path).name}"


@pytest.fixture
def text_plugins(monkeypatch):
    monkeypatch.setitem(OCRS, "easyocr", _ColorOCR)
    monkeypatch.setitem(TRANSCRIBERS, "whisper", _NameTranscriber)


def test_parallel_run_keeps_speech_and_screen_text(tmp_path, color_encoder, text_plugins):
    """--transcribe and --ocr must give the same result with and without --workers."""
    folder = tmp_path / "videos"
    folder.mkdir()
    blue, green, red = COLORS["blue"], COLORS["green"], COLORS["red"]
    _make_video(folder / "a.avi", [blue, blue, red, green])
    _make_video(folder / "b.avi", [green, red, blue])  # starts with the caption a.avi ended on
    serial, parallel = tmp_path / "db-serial", tmp_path / "db-parallel"
    flags = ["--encoder", "test-color", "--fps", "1", "--transcribe", "--ocr", "--ocr-every", "1"]
    main(["index", str(folder), "--out", str(serial), *flags])
    main(["index", str(folder), "--out", str(parallel), "--workers", "2", *flags])
    for name in ("transcript.json", "screen_text.json"):
        assert (parallel / name).is_file(), f"--workers 2 saved no {name}"
        assert json.loads((parallel / name).read_text()) == json.loads((serial / name).read_text())


@pytest.mark.parametrize("registry, name, method", [(OCRS, "easyocr", "read"), (TRANSCRIBERS, "whisper", "segments")])
def test_parallel_text_failure_skips_only_that_video(
    tmp_path, color_encoder, text_plugins, monkeypatch, capsys, registry, name, method
):
    """An OCR or speech error on the first video is reported and the next one is still indexed."""
    folder = _make_folder(tmp_path)
    working = getattr(registry[name], method)
    calls = []

    def fail_first(self, arg):
        calls.append(arg)
        if len(calls) == 1:
            raise RuntimeError("model crashed")
        return working(self, arg)

    monkeypatch.setattr(registry[name], method, fail_first)
    vs = VidSearch(encoder="test-color", fps=1, ocr="easyocr", transcriber="whisper")
    vs.add_path(str(folder), workers=2)
    err = capsys.readouterr().err
    assert "a-blue.avi" in err and "model crashed" in err
    assert "1 file(s) could not be fully indexed" in err
    assert {Path(s["video"]).name for s in vs.transcript.segments} == {"b-red.avi"}


def test_parallel_screen_text_matches_serial_across_batches(tmp_path, color_encoder, text_plugins):
    """A caption that carries over from one batch to the next is still saved only once."""
    folder = tmp_path / "videos"
    folder.mkdir()
    blue, green, red = COLORS["blue"], COLORS["green"], COLORS["red"]
    _make_video(folder / "a.avi", [blue, blue, blue, red, red, green])
    _make_video(folder / "b.avi", [red, red, red])
    serial, parallel = (
        VidSearch(encoder="test-color", fps=1, batch_size=2, ocr="easyocr", ocr_every=1) for _ in range(2)
    )
    serial.add_path(str(folder))
    parallel.add_path(str(folder), workers=2)
    assert parallel.screen_text.segments == serial.screen_text.segments


class _ScriptedWorkers:
    """Stands in for multiprocessing so that worker messages arrive in a fixed order."""

    def __init__(self, folder, script):
        self.script = [(str(folder / name), batch) for name, batch in script]  # batch None = end of video
        self.started = set()

    def Queue(self, maxsize=0):
        return self

    def Process(self, target, args, daemon):
        return SimpleNamespace(start=lambda: self.started.add(args[0]), join=lambda: None, terminate=lambda: None)

    def get(self, timeout=None):
        for i, (path, batch) in enumerate(self.script):
            if path in self.started:
                del self.script[i]
                return path, batch, None
        raise AssertionError("hang: waiting for a video that was never started")

    def close(self):
        pass

    def join_thread(self):
        pass


def _frame(color):
    return Image.new("RGB", (4, 4), color)


def _scripted_folder(tmp_path, monkeypatch, names, script):
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in names:
        (folder / name).touch()
    workers = _ScriptedWorkers(folder, script)
    monkeypatch.setattr(multiprocessing, "get_context", lambda method: workers)
    return folder


def _fail_unless_blue(image):
    if image.getpixel((0, 0)) != (0, 0, 255):
        raise RuntimeError("model crashed")


@pytest.mark.parametrize("failing", ["encoder", "ocr"])
def test_parallel_does_not_hang_when_two_videos_fail_early(
    tmp_path, color_encoder, text_plugins, monkeypatch, capsys, failing
):
    """Both workers are still sending when their videos fail; the third video must still be started."""
    script = [
        ("a.avi", [(0.0, _frame("red"))]),
        ("b.avi", [(0.0, _frame("red"))]),
        ("a.avi", [(1.0, _frame("red"))]),
        ("b.avi", [(1.0, _frame("red"))]),
        ("a.avi", None),
        ("b.avi", None),
        ("c.avi", [(0.0, _frame("blue"))]),
        ("c.avi", None),
    ]
    folder = _scripted_folder(tmp_path, monkeypatch, ["a.avi", "b.avi", "c.avi"], script)
    owner, method = (_ColorEncoder, "encode_images") if failing == "encoder" else (_ColorOCR, "read")
    working = getattr(owner, method)

    def crash_on_red(self, arg):
        _fail_unless_blue(arg[0] if failing == "encoder" else arg)
        return working(self, arg)

    monkeypatch.setattr(owner, method, crash_on_red)
    vs = VidSearch(encoder="test-color", batch_size=1, ocr="easyocr" if failing == "ocr" else None)
    assert vs.add_path(str(folder), workers=2) == 1
    assert "2 file(s) could not be fully indexed" in capsys.readouterr().err


def test_parallel_drops_later_batches_of_a_failed_video(tmp_path, color_encoder, text_plugins, monkeypatch):
    """Frames still arriving for a failed video must be freed, not kept until the run ends."""
    late = _frame("red")
    late_ref = weakref.ref(late)
    script = [
        ("a.avi", [(0.0, _frame("red"))]),
        ("a.avi", [(1.0, late)]),
        ("b.avi", [(0.0, _frame("blue"))]),
        ("a.avi", None),
        ("b.avi", None),
    ]
    folder = _scripted_folder(tmp_path, monkeypatch, ["a.avi", "b.avi"], script)
    del late, script
    kept_during_next_video = []

    def read(self, image):
        _fail_unless_blue(image)
        kept_during_next_video.append(late_ref() is not None)
        return ""

    monkeypatch.setattr(_ColorOCR, "read", read)
    VidSearch(encoder="test-color", batch_size=1, ocr="easyocr").add_path(str(folder), workers=2)
    assert kept_during_next_video == [False]


def test_workers_one_stays_serial(tmp_path, color_encoder, monkeypatch):
    folder = _make_folder(tmp_path)

    def _must_not_run(self, videos, workers):
        raise AssertionError("workers=1 must not spawn the parallel pipeline")

    monkeypatch.setattr(VidSearch, "_add_videos_parallel", _must_not_run)
    vs = VidSearch(encoder="test-color", extractor="fixed_fps", fps=1)
    assert vs.add_path(str(folder), workers=1) == 4  # 2 videos x 2 sampled frames at fps=1


def test_cli_rejects_nonpositive_workers():
    with pytest.raises(SystemExit) as e:
        main(["index", "x.mp4", "--workers", "0"])
    assert "--workers must be >= 1" in str(e.value.code)


def test_cli_workers_flag_reaches_add_path(monkeypatch):
    seen = {}

    class _Recorder:
        def __init__(self, **kwargs):
            pass

        def add_path(self, path, workers=1, incremental=False, save_to=None, max_download_mb=2000):
            seen["workers"] = workers

        def save(self, out):
            pass

    monkeypatch.setattr("vidsearch.cli.VidSearch", _Recorder)
    main(["index", "video.mp4", "--workers", "3"])
    assert seen["workers"] == 3
