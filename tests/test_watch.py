"""Tests for `vidsearch watch` (issue #90), offline and without watchdog installed.
"""
import logging
import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli, cli_watch
from vidsearch import watch as watch_mod
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.registry import register_encoder, register_extractor


@register_encoder("fake_watch_enc")
class FakeEncoder(Encoder):
    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_extractor("fake_watch_frames")
class FakeExtractor(Extractor):
    """3 tiny frames for any path, so the "videos" in these tests are just a few bytes."""

    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        for i in range(3):
            yield i / self.fps, Image.new("RGB", (4, 4))


class FakeObserver:
    last = None

    def __init__(self):
        self.started = self.stopped = self.joined = False
        FakeObserver.last = self

    def schedule(self, handler, path, recursive=False):
        self.handler, self.path, self.recursive = handler, path, recursive

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def join(self, timeout=None):
        self.joined = True


@pytest.fixture
def fake_watchdog(monkeypatch):
    events = types.ModuleType("watchdog.events")
    events.FileSystemEventHandler = type("FileSystemEventHandler", (), {})
    observers = types.ModuleType("watchdog.observers")
    observers.Observer = FakeObserver
    monkeypatch.setitem(sys.modules, "watchdog", types.ModuleType("watchdog"))
    monkeypatch.setitem(sys.modules, "watchdog.events", events)
    monkeypatch.setitem(sys.modules, "watchdog.observers", observers)
    FakeObserver.last = None
    return FakeObserver


@pytest.fixture
def no_watchdog(monkeypatch):
    for name in ("watchdog", "watchdog.events", "watchdog.observers"):
        monkeypatch.setitem(sys.modules, name, None)  # None makes the import fail, even if it is installed


def fire(event_type, path, dest="", is_dir=False):
    """Deliver one file event to the handler the watcher registered."""
    event = SimpleNamespace(event_type=event_type, src_path=str(path), dest_path=str(dest), is_directory=is_dir)
    FakeObserver.last.handler.on_any_event(event)


def run_steps(*steps):
    """A `stop` callback that runs one step per poll and stops when all have run."""
    pending = list(steps)

    def stop():
        if not pending:
            return True
        pending.pop(0)()
        return False

    return stop


def write(path, size=10):
    with open(path, "wb") as f:
        f.write(b"x" * size)


def new_vs():
    return VidSearch(encoder="fake_watch_enc", extractor="fake_watch_frames")


class SpyVS:
    """Records add_path calls instead of indexing."""

    def __init__(self):
        self.calls = []

    def add_path(self, path, **kw):
        self.calls.append((path, kw))
        return 0


def no_sleep(seconds):
    pass


def _watch(vs, folder, db, *steps, **kw):
    return watch_mod.watch(vs, str(folder), str(db),
                           poll=0.01, sleep=no_sleep,
                           stop=run_steps(*steps), **kw)


# ---- the watch loop ----


def test_new_video_is_indexed_and_saved(fake_watchdog, tmp_path):
    folder, db = tmp_path / "videos", tmp_path / "db"
    folder.mkdir()
    video = folder / "a.mp4"

    def copy_in():
        write(video)
        fire("created", video)

    vs = new_vs()
    assert _watch(vs, folder, db, copy_in) == 3
    loaded = VidSearch.load(str(db))
    assert [os.path.basename(m["video"]) for m in loaded.index.metas] == ["a.mp4"] * 3
    assert [os.path.basename(p) for p in loaded.videos] == ["a.mp4"]


def test_existing_videos_are_indexed_on_start_and_skipped_next_time(fake_watchdog, tmp_path, caplog):
    folder, db = tmp_path / "videos", tmp_path / "db"
    folder.mkdir()
    write(folder / "a.mp4")
    assert _watch(new_vs(), folder, db) == 3
    # since #209 core reports progress through the logger, not print
    with caplog.at_level(logging.INFO, logger="vidsearch"):
        assert _watch(VidSearch.load(str(db)), folder, db) == 0
    assert "skipping a.mp4" in caplog.text
    assert len(VidSearch.load(str(db)).index.metas) == 3


def test_observer_watches_the_folder_recursively_and_is_stopped(fake_watchdog, tmp_path):
    _watch(SpyVS(), tmp_path, tmp_path / "db")
    obs = FakeObserver.last
    assert obs.path == os.path.abspath(str(tmp_path))
    assert obs.recursive and obs.started and obs.stopped and obs.joined


def test_non_video_folder_and_delete_events_are_ignored(fake_watchdog, tmp_path):
    write(tmp_path / "notes.txt")
    (tmp_path / "clips.mp4").mkdir()

    def noise():
        fire("created", tmp_path / "notes.txt")
        fire("created", tmp_path / "clips.mp4", is_dir=True)
        fire("deleted", tmp_path / "gone.mp4")

    vs = SpyVS()
    _watch(vs, tmp_path, tmp_path / "db", noise)
    assert len(vs.calls) == 1  # only the scan at start-up


def test_rename_into_a_video_name_triggers_a_rescan(fake_watchdog, tmp_path):
    def finish_download():
        write(tmp_path / "a.mp4")
        fire("moved", tmp_path / "a.mp4.part", dest=tmp_path / "a.mp4")

    vs = SpyVS()
    _watch(vs, tmp_path, tmp_path / "db", finish_download)
    assert len(vs.calls) == 2


def test_rescan_reuses_the_incremental_path_and_saves_to_db(fake_watchdog, tmp_path):
    def copy_in():
        write(tmp_path / "a.mp4")
        fire("created", tmp_path / "a.mp4")

    vs = SpyVS()
    _watch(vs, tmp_path, tmp_path / "db", copy_in, workers=3)
    expected = (os.path.abspath(str(tmp_path)), {"workers": 3, "incremental": True, "save_to": str(tmp_path / "db")})
    assert vs.calls == [expected, expected]


def test_many_events_for_one_copy_cause_one_rescan(fake_watchdog, tmp_path):
    def copy_in():
        write(tmp_path / "a.mp4")
        fire("created", tmp_path / "a.mp4")
        for _ in range(5):
            fire("modified", tmp_path / "a.mp4")

    vs = SpyVS()
    _watch(vs, tmp_path, tmp_path / "db", copy_in)
    assert len(vs.calls) == 2


def test_file_deleted_before_it_settles_is_not_indexed(fake_watchdog, tmp_path):
    def created_then_gone():
        fire("created", tmp_path / "a.mp4")  # the file never exists on disk

    vs = SpyVS()
    _watch(vs, tmp_path, tmp_path / "db", created_then_gone)
    assert len(vs.calls) == 1


def test_ctrl_c_while_waiting_exits_cleanly(fake_watchdog, tmp_path, capsys):
    def ctrl_c():
        raise KeyboardInterrupt

    _watch(SpyVS(), tmp_path, tmp_path / "db", ctrl_c)
    assert "stopped watching" in capsys.readouterr().err
    assert FakeObserver.last.stopped and FakeObserver.last.joined


def test_ctrl_c_while_indexing_exits_cleanly(fake_watchdog, tmp_path, capsys):
    class Interrupted(SpyVS):
        def add_path(self, path, **kw):
            raise KeyboardInterrupt

    _watch(Interrupted(), tmp_path, tmp_path / "db")
    assert "stopped watching" in capsys.readouterr().err
    assert FakeObserver.last.stopped and FakeObserver.last.joined


def test_missing_watchdog_gives_the_install_hint(no_watchdog, tmp_path):
    with pytest.raises(SystemExit, match=r"vidsearch\[watch\]"):
        _watch(SpyVS(), tmp_path, tmp_path / "db")


def test_watch_rejects_a_missing_folder(fake_watchdog, tmp_path):
    with pytest.raises(SystemExit, match="not a folder"):
        _watch(SpyVS(), tmp_path / "nope", tmp_path / "db")


# ---- waiting for a copy to finish ----


def test_wait_until_settled_waits_while_the_file_grows(tmp_path):
    video = tmp_path / "a.mp4"
    write(video, 1)
    growth = [2, 3]  # the copy is still running for the first two checks
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if growth:
            write(video, growth.pop(0))

    assert watch_mod.wait_until_settled({str(video)}, 2.0, sleep) == {str(video)}
    assert sleeps == [2.0, 2.0, 2.0]


def test_wait_until_settled_drops_files_that_disappear(tmp_path):
    kept, gone = tmp_path / "a.mp4", tmp_path / "b.mp4"
    write(kept)
    write(gone)

    def sleep(seconds):
        if gone.exists():
            os.remove(gone)

    assert watch_mod.wait_until_settled({str(kept), str(gone)}, 1.0, sleep) == {str(kept)}


# ---- the CLI command ----


@pytest.fixture
def cli_run(tmp_path, monkeypatch, fake_watchdog):
    """Run `vidsearch watch` with VidSearch and watch() replaced; return what they were called with."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "user"))  # ignore the developer's own config file
    for key in ("INDEX_FPS", "INDEX_ENCODER"):
        monkeypatch.delenv("VIDSEARCH_" + key, raising=False)
    (tmp_path / "videos").mkdir()
    seen = {}

    class FakeVidSearch:
        def __init__(self, **kw):
            seen["new"] = kw

        @classmethod
        def load(cls, db):
            seen["load"] = db
            return cls.__new__(cls)

    monkeypatch.setattr(cli_watch, "VidSearch", FakeVidSearch)
    monkeypatch.setattr(cli_watch, "watch", lambda vs, folder, db, **kw: seen.update(vs=vs, watch=(folder, db, kw)))
    monkeypatch.setattr(cli_watch, "get", lambda table, name, **kw: (name, kw))  # no real Whisper or EasyOCR

    def run(*flags):
        seen.clear()
        cli.main(["watch", "videos", *flags])
        return seen

    run.seen = seen
    return run


def test_cli_creates_an_index_with_the_index_defaults(cli_run):
    seen = cli_run("--db", "newdb")
    assert seen["new"] == {"encoder": "siglip", "index": "numpy", "fps": 1.0, "extractor": "fixed_fps",
                           "encoder_kw": {}, "transcriber": "subtitles", "transcriber_kw": {},
                           "ocr": None, "ocr_kw": {"languages": ["en"]}, "ocr_every": 2.0}
    assert seen["watch"] == ("videos", "newdb", {"settle": 2.0, "workers": 1})


def test_cli_passes_index_flags_and_settle(cli_run):
    seen = cli_run("--db", "newdb", "--encoder", "mobileclip", "--extractor", "scene", "--fps", "4",
                   "--device", "cpu", "--settle", "5", "--workers", "2")
    new = seen["new"]
    assert (new["encoder"], new["extractor"], new["fps"]) == ("mobileclip", "scene", 4.0)
    assert new["encoder_kw"] == {"device": "cpu"}
    assert seen["watch"] == ("videos", "newdb", {"settle": 5.0, "workers": 2})


SPEECH_AND_OCR = ["--transcribe", "--whisper-model", "small", "--language", "bn",
                  "--ocr", "--ocr-langs", "en,bn", "--ocr-every", "5"]


def test_cli_new_index_can_transcribe_and_ocr(cli_run):
    new = cli_run("--db", "newdb", *SPEECH_AND_OCR)["new"]
    assert (new["transcriber"], new["transcriber_kw"]) == ("whisper", {"model": "small", "language": "bn"})
    assert (new["ocr"], new["ocr_kw"], new["ocr_every"]) == ("easyocr", {"languages": ["en", "bn"]}, 5.0)


def test_cli_existing_index_reattaches_speech_and_ocr(cli_run, tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "config.json").write_text("{}")
    vs = cli_run("--db", "old", *SPEECH_AND_OCR)["vs"]
    assert vs.transcriber == ("whisper", {"model": "small", "language": "bn"})
    assert vs.ocr == ("easyocr", {"languages": ["en", "bn"]})
    assert vs.ocr_every == 5.0


def test_cli_existing_index_can_disable_automatic_subtitles(cli_run, tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "config.json").write_text("{}")
    vs = cli_run("--db", "old")["vs"]
    assert vs.transcriber == ("subtitles", {})
    vs = cli_run("--db", "old", "--subtitles", "off")["vs"]
    assert not hasattr(vs, "transcriber") and not hasattr(vs, "ocr")


def test_cli_reads_the_index_section_of_the_config_file(cli_run, tmp_path):
    (tmp_path / ".vidsearch.toml").write_text('[index]\nencoder = "mobileclip"\nfps = 2.0\n')
    assert cli_run()["new"]["encoder"] == "mobileclip"
    assert cli_run()["new"]["fps"] == 2.0
    assert cli_run("--fps", "3")["new"]["fps"] == 3.0  # a flag still wins


def test_cli_reads_vidsearch_index_env_vars(cli_run, monkeypatch):
    monkeypatch.setenv("VIDSEARCH_INDEX_FPS", "4")
    assert cli_run()["new"]["fps"] == 4.0


def test_cli_loads_an_existing_index_and_ignores_index_flags(cli_run, tmp_path, capsys):
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "config.json").write_text("{}")
    seen = cli_run("--db", "old", "--encoder", "mobileclip")
    assert seen["load"] == "old" and "new" not in seen
    assert "using the index in old" in capsys.readouterr().err


@pytest.mark.parametrize("flags, message", [
    (["--settle", "0"], "--settle must be > 0"),
    (["--workers", "0"], "--workers must be >= 1"),
])
def test_cli_rejects_bad_values(cli_run, flags, message):
    with pytest.raises(SystemExit, match=message):
        cli_run(*flags)


def test_cli_rejects_a_missing_folder(cli_run):
    with pytest.raises(SystemExit, match="not a folder"):
        cli.main(["watch", "nope"])


def test_cli_checks_watchdog_before_loading_the_model(cli_run, no_watchdog):
    with pytest.raises(SystemExit, match=r"vidsearch\[watch\]"):
        cli_run("--db", "newdb")
    assert "new" not in cli_run.seen and "load" not in cli_run.seen
