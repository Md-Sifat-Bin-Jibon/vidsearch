"""Audio-only media can be indexed for speech without inventing video frames."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from vidsearch.cli import main
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.registry import ENCODERS, TRANSCRIBERS
from vidsearch.transcribers.base import Transcriber


class _TinyEncoder(Encoder):
    def encode_images(self, images):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(images), 1))

    def encode_text(self, texts):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


class _SyntheticTranscriber(Transcriber):
    def __init__(self, **kwargs):
        pass

    def segments(self, path):
        if Path(path).name == "audio-only.mp4":
            yield 0.2, 0.8, "synthetic speech from audio only"


@pytest.fixture
def cli_plugins(monkeypatch):
    monkeypatch.setitem(ENCODERS, "test-audio-only", _TinyEncoder)
    monkeypatch.setitem(TRANSCRIBERS, "whisper", _SyntheticTranscriber)


def _make_audio_only_mp4(path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate the audio-only MP4 fixture")
    if shutil.which("ffprobe") is None and importlib.util.find_spec("av") is None:
        pytest.skip("ffprobe or the optional PyAV package is required to identify the audio stream")
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:a",
            "aac",
            "-vn",
            str(path),
        ],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    return path


def _make_video(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 4, (16, 16))
    try:
        assert writer.isOpened(), "OpenCV could not create the video test fixture"
        for _ in range(8):
            writer.write(np.full((16, 16, 3), 128, dtype=np.uint8))
    finally:
        writer.release()
    return path


def _make_mixed_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "videos"
    folder.mkdir()
    _make_audio_only_mp4(folder / "audio-only.mp4")
    _make_video(folder / "video.avi")
    (folder / "broken.mp4").write_bytes(b"not a valid media file")
    return folder


def _saved_metas(db: Path):
    return json.loads((db / "metas.json").read_text(encoding="utf-8"))["metas"]


def test_cli_transcribes_audio_only_with_zero_frames(tmp_path, cli_plugins):
    audio = _make_audio_only_mp4(tmp_path / "audio-only.mp4")
    db = tmp_path / "db"

    main(["index", str(audio), "--encoder", "test-audio-only", "--transcribe", "--out", str(db)])

    assert _saved_metas(db) == []
    assert np.load(db / "vectors.npy", allow_pickle=False).shape == (0, 0)
    segments = json.loads((db / "transcript.json").read_text(encoding="utf-8"))["segments"]
    assert len(segments) == 1
    assert segments[0]["text"] == "synthetic speech from audio only"
    assert Path(segments[0]["video"]) == audio

    loaded = VidSearch.load(str(db))
    assert loaded.search("synthetic speech", mode="speech", k=1)[0]["video"] == str(audio)
    assert loaded.search("anything", mode="visual", k=1) == []


@pytest.mark.parametrize("workers", [1, 2])
def test_cli_folder_transcribes_audio_only_and_continues_past_corrupt_video(
    tmp_path, capsys, cli_plugins, workers
):
    folder = _make_mixed_folder(tmp_path)
    db = tmp_path / f"db-{workers}"

    main(
        [
            "index",
            str(folder),
            "--encoder",
            "test-audio-only",
            "--transcribe",
            "--workers",
            str(workers),
            "--out",
            str(db),
        ]
    )

    assert {Path(meta["video"]).name for meta in _saved_metas(db)} == {"video.avi"}
    segments = json.loads((db / "transcript.json").read_text(encoding="utf-8"))["segments"]
    assert [Path(segment["video"]).name for segment in segments] == ["audio-only.mp4"]
    err = capsys.readouterr().err
    assert "skipped broken.mp4: Could not open video" in err
    assert "1 file(s) could not be fully indexed" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("workers", [1, 2])
def test_cli_folder_skips_audio_only_without_transcribe_and_keeps_video(
    tmp_path, capsys, cli_plugins, workers
):
    folder = _make_mixed_folder(tmp_path)
    db = tmp_path / f"db-{workers}"

    main(["index", str(folder), "--encoder", "test-audio-only", "--workers", str(workers), "--out", str(db)])

    assert {Path(meta["video"]).name for meta in _saved_metas(db)} == {"video.avi"}
    assert not (db / "transcript.json").exists()
    err = capsys.readouterr().err
    assert "skipped audio-only.mp4: Audio-only file has no video frames" in err
    assert "skipped broken.mp4: Could not open video" in err
    assert "2 file(s) could not be fully indexed" in err
    assert "Traceback" not in err


def test_cli_keeps_missing_file_error(tmp_path, cli_plugins):
    missing = tmp_path / "missing.mp4"

    with pytest.raises(SystemExit, match="File not found"):
        main(["index", str(missing), "--encoder", "test-audio-only", "--out", str(tmp_path / "db")])
