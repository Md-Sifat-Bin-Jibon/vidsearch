"""--workers N decodes videos in parallel while results stay identical to serial (issue #101)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vidsearch.cli import main
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.registry import ENCODERS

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

        def add_path(self, path, workers=1, incremental=False, save_to=None):
            seen["workers"] = workers

        def save(self, out):
            pass

    monkeypatch.setattr("vidsearch.cli.VidSearch", _Recorder)
    main(["index", "video.mp4", "--workers", "3"])
    assert seen["workers"] == 3
