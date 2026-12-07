"""Open a search hit in a video player at its timestamp (issue #95).

mpv, vlc and ffplay can seek to a start time; when none of them is installed the
hit's file is handed to the OS default opener, which plays it from the beginning.
Everything spawns as an argument list - no shell=True - and non-blocking
(Popen), so the CLI can exit while the player stays open.
"""
import os
import shutil
import subprocess
import sys

# (executable, argument templates) in order of preference; {t} becomes seconds.
_PLAYERS = (
    ("mpv", ("--start={t:.3f}",)),
    ("vlc", ("--start-time={t:.3f}",)),
    ("ffplay", ("-ss", "{t:.3f}")),
)

OS_OPENERS = {"darwin": ["open"], "win32": None, "linux": ["xdg-open"]}


def open_hit(video: str, t: float) -> str:
    """Open `video` at second `t` with the best available player.

    Returns the player description for the CLI's stderr line. Raises SystemExit
    with a one-line reason when the chosen opener cannot be launched.
    """
    for exe, templates in _PLAYERS:
        path = shutil.which(exe)
        if not path:
            continue
        args = [path] + [tpl.format(t=t) for tpl in templates] + [video]
        try:
            subprocess.Popen(args)
        except OSError as e:
            raise SystemExit(f"Could not open {video} with {exe}: {e}") from None
        return exe
    # No seek-capable player installed: fall back to the OS default opener.
    if sys.platform == "win32":
        try:
            os.startfile(video)
        except OSError as e:
            raise SystemExit(f"Could not open {video}: {e}") from None
    else:
        opener = OS_OPENERS.get(sys.platform, OS_OPENERS["linux"])
        try:
            subprocess.Popen(opener + [video])
        except OSError as e:
            raise SystemExit(f"Could not open {video}: {e}") from None
    return "your default video player"
