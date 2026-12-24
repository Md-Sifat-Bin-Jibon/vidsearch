"""`vidsearch index --dry-run` lists what would be indexed and writes nothing (issue #171)."""

import os
from typing import List

import cv2
import numpy as np
import pytest
from PIL import Image

from vidsearch import core
from vidsearch.cli import main
from vidsearch.dryrun import estimate, plan
from vidsearch.encoders.base import Encoder
from vidsearch.registry import ENCODERS


class _TinyEncoder(Encoder):
    dim = 3

    def encode_images(self, images: List[Image.Image]) -> np.ndarray:
        return np.tile(np.eye(3, dtype=np.float32)[:1], (len(images), 1))

    def encode_text(self, texts: List[str]) -> np.ndarray:
        return np.tile(np.eye(3, dtype=np.float32)[:1], (len(texts), 1))


def _video(path, seconds=3, rate=4):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), rate, (32, 32))
    try:
        assert writer.isOpened(), "OpenCV could not create the MJPG test video"
        for _ in range(seconds * rate):
            writer.write(np.full((32, 32, 3), 128, dtype=np.uint8))
    finally:
        writer.release()
    return path


@pytest.fixture
def folder(tmp_path):
    videos = tmp_path / "videos"
    (videos / "sub").mkdir(parents=True)
    _video(videos / "a.avi")
    _video(videos / "sub" / "b.avi")
    (videos / "notes.txt").write_text("not a video")
    return videos


def test_dry_run_lists_videos_and_frames_without_loading_a_model(folder, tmp_path, capsys, monkeypatch):
    def no_model(*args, **kwargs):
        raise AssertionError("--dry-run must not build the pipeline or load a model")

    monkeypatch.setattr(core.VidSearch, "__init__", no_model)
    db = tmp_path / "db"
    main(["index", str(folder), "--dry-run", "--fps", "1", "--out", str(db)])
    out = capsys.readouterr().out
    assert "would index 2 video(s), about 6 frames at 1 fps" in out
    assert str(folder / "a.avi") in out and str(folder / "sub" / "b.avi") in out
    assert "notes.txt" not in out
    assert f"nothing was written to {db}" in out
    assert not db.exists()


def test_frame_estimate_matches_what_indexing_keeps(folder, tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(ENCODERS, "test-tiny", _TinyEncoder)
    video = str(folder / "a.avi")
    for fps in (1, 2):
        main(["index", video, "--encoder", "test-tiny", "--fps", str(fps), "--out", str(tmp_path / f"db{fps}")])
        captured = capsys.readouterr()  # the summary goes through logging
        assert f"indexed {estimate(video, fps)['frames']} frames" in captured.out + captured.err


def test_dry_run_reports_what_incremental_would_skip(folder, tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(ENCODERS, "test-tiny", _TinyEncoder)
    db = tmp_path / "db"
    main(["index", str(folder / "a.avi"), "--encoder", "test-tiny", "--fps", "2", "--out", str(db)])
    before = {f: (db / f).stat().st_mtime_ns for f in os.listdir(db)}
    capsys.readouterr()

    main(["index", str(folder), "--incremental", "--dry-run", "--out", str(db)])
    out = capsys.readouterr().out
    assert "would index 1 video(s), about 6 frames at 2 fps" in out  # the saved fps, as a real run would use
    assert "would skip 1 video(s), already indexed and unchanged" in out
    skipped = out.split("would skip", 1)[1]
    assert str(folder / "a.avi") in skipped and str(folder / "sub" / "b.avi") not in skipped
    assert {f: (db / f).stat().st_mtime_ns for f in os.listdir(db)} == before  # nothing written or added


def test_plan_without_existing_index_skips_nothing(folder):
    result = plan(str(folder), fps=1.0)
    assert [os.path.basename(v["video"]) for v in result["index"]] == ["a.avi", "b.avi"]
    assert result["skip"] == []


def test_dry_run_on_a_missing_path_is_a_clear_error(tmp_path):
    with pytest.raises(SystemExit, match="File not found"):
        main(["index", str(tmp_path / "nope.mp4"), "--dry-run", "--out", str(tmp_path / "db")])
