import subprocess

import pytest

from vidsearch import export


def _hit(video, t):
    return {"score": 0.9, "video": str(video), "t": t, "time": "0:00"}


@pytest.fixture
def fake_ffmpeg(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(export.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(export.subprocess, "run", fake_run)
    return calls


def test_export_clips_uses_list_args(tmp_path, fake_ffmpeg):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"")
    out_dir = tmp_path / "out"
    paths = export.export_clips([_hit(video, 10.0)], str(out_dir))
    cmd, kwargs = fake_ffmpeg[0]
    assert isinstance(cmd, list)
    assert not kwargs.get("shell")
    assert cmd[cmd.index("-ss") + 1] == "7.00"
    assert cmd[cmd.index("-t") + 1] == "6.00"
    assert str(video) in cmd
    assert paths == [str(out_dir / "01_a_10s.mp4")]
    assert out_dir.is_dir()


def test_export_clips_clamps_start_at_zero(tmp_path, fake_ffmpeg):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"")
    export.export_clips([_hit(video, 1.0)], str(tmp_path / "out"))
    cmd = fake_ffmpeg[0][0]
    assert cmd[cmd.index("-ss") + 1] == "0.00"
    assert cmd[cmd.index("-t") + 1] == "4.00"


def test_export_requires_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(export.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="ffmpeg not found"):
        export.export_clips([], str(tmp_path))


def test_export_reports_ffmpeg_failure(tmp_path, monkeypatch):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"")

    def failing_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")

    monkeypatch.setattr(export.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(export.subprocess, "run", failing_run)
    with pytest.raises(SystemExit, match="ffmpeg failed"):
        export.export_clips([_hit(video, 5.0)], str(tmp_path / "out"))
