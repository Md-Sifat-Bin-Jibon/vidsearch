"""--open launches the top hit in a player at its timestamp, all mocked offline (issue #95)."""
import pytest

from vidsearch import cli
from vidsearch import player as player_mod
from vidsearch.player import open_hit


@pytest.fixture
def no_popen(monkeypatch):
    """Replace subprocess.Popen with a recorder; player.py never launches real players."""
    calls = []

    def fake_popen(args, **kwargs):
        calls.append((list(args), kwargs))
        return f"popen({args[0]})"

    monkeypatch.setattr(player_mod.subprocess, "Popen", fake_popen)
    return calls


def test_mpv_opens_with_start_flag(monkeypatch, no_popen):
    monkeypatch.setattr(player_mod.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "mpv" else None)
    assert open_hit("/v/a.mp4", 12.5) == "mpv"
    args, kwargs = no_popen[0]
    assert args == ["/usr/bin/mpv", "--start=12.500", "/v/a.mp4"]
    assert "shell" not in kwargs or kwargs["shell"] is False  # never through a shell


def test_vlc_opens_with_start_time_flag(monkeypatch, no_popen):
    monkeypatch.setattr(player_mod.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "vlc" else None)
    assert open_hit("/v/a.mp4", 61.0) == "vlc"
    assert no_popen[0][0] == ["/usr/bin/vlc", "--start-time=61.000", "/v/a.mp4"]


def test_ffplay_opens_with_dash_ss(monkeypatch, no_popen):
    monkeypatch.setattr(player_mod.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "ffplay" else None)
    assert open_hit("/v/a.mp4", 7.25) == "ffplay"
    assert no_popen[0][0] == ["/usr/bin/ffplay", "-ss", "7.250", "/v/a.mp4"]


def test_mpv_preferred_when_all_installed(monkeypatch, no_popen):
    monkeypatch.setattr(player_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert open_hit("/v/a.mp4", 1.0) == "mpv"
    assert len(no_popen) == 1  # exactly one player launched


def test_no_player_falls_back_to_xdg_open(monkeypatch, no_popen):
    monkeypatch.setattr(player_mod.sys, "platform", "linux")  # pin: real runners are darwin/win32
    monkeypatch.setattr(player_mod.shutil, "which", lambda name: None)
    assert open_hit("/v/a.mp4", 3.0) == "your default video player"
    assert no_popen[0][0] == ["xdg-open", "/v/a.mp4"]


def test_macos_fallback_uses_open(monkeypatch, no_popen):
    monkeypatch.setattr(player_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(player_mod.sys, "platform", "darwin")
    assert open_hit("/v/a.mp4", 3.0) == "your default video player"
    assert no_popen[0][0] == ["open", "/v/a.mp4"]


def test_windows_fallback_uses_startfile(monkeypatch, no_popen):
    opened = []
    monkeypatch.setattr(player_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(player_mod.sys, "platform", "win32")
    monkeypatch.setattr(player_mod.os, "startfile", lambda v: opened.append(v), raising=False)
    assert open_hit("/v/a.mp4", 3.0) == "your default video player"
    assert opened == ["/v/a.mp4"]
    assert no_popen == []  # no subprocess spawn on the Windows path


def test_player_launch_failure_is_one_liner(monkeypatch, no_popen):
    def boom(args, **kwargs):
        raise OSError("cannot execute")

    monkeypatch.setattr(player_mod.subprocess, "Popen", boom)
    monkeypatch.setattr(player_mod.shutil, "which", lambda name: "/usr/bin/mpv" if name == "mpv" else None)
    with pytest.raises(SystemExit) as e:
        open_hit("/v/a.mp4", 3.0)
    assert "Could not open /v/a.mp4" in str(e.value.code)
    assert "cannot execute" in str(e.value.code)


def test_os_open_failure_is_one_liner(monkeypatch, no_popen):
    def boom(args, **kwargs):
        raise OSError("no xdg-open")

    monkeypatch.setattr(player_mod.subprocess, "Popen", boom)
    monkeypatch.setattr(player_mod.sys, "platform", "linux")  # pin the xdg-open fallback path
    monkeypatch.setattr(player_mod.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as e:
        open_hit("/v/a.mp4", 3.0)
    assert "Could not open /v/a.mp4" in str(e.value.code)


class _FakeIndex:
    def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
                   sort="score", top_per_video=None):
        return [
            {"score": 0.9, "video": "/v/a.mp4", "t": 3.0, "time": "0:03", "source": "visual"},
            {"score": 0.5, "video": "/v/b.mp4", "t": 7.0, "time": "0:07", "source": "speech", "text": "hi"},
        ]


def test_cli_open_flag_opens_top_hit(monkeypatch):
    opened = []
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    monkeypatch.setattr(cli, "open_hit", lambda video, t: opened.append((video, t)) or "mpv")
    cli.main(["search", "query", "--db", "x", "--open"])
    assert opened == [("/v/a.mp4", 3.0)]  # the top hit only


def test_cli_open_flag_silent_without_hits(monkeypatch):
    class EmptyIndex(_FakeIndex):
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
                   sort="score", top_per_video=None):
            return []

    opened = []
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: EmptyIndex()))
    monkeypatch.setattr(cli, "open_hit", lambda video, t: opened.append((video, t)) or "mpv")
    cli.main(["search", "query", "--db", "x", "--open"])
    assert opened == []


def test_cli_without_open_flag_never_launches(monkeypatch):
    opened = []
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    monkeypatch.setattr(cli, "open_hit", lambda video, t: opened.append((video, t)) or "mpv")
    cli.main(["search", "query", "--db", "x"])
    assert opened == []


def test_cli_open_message_goes_to_stderr(monkeypatch, capsys):
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    monkeypatch.setattr(cli, "open_hit", lambda video, t: "mpv")
    cli.main(["search", "query", "--db", "x", "--open", "--json"])
    out, err = capsys.readouterr()
    assert "opening a.mp4 at 0:03 with mpv" in err
    assert "opening" not in out  # --json stdout stays clean
