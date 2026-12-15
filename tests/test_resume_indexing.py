"""--resume: continue an interrupted indexing run (issue #102).

`--resume` loads the existing index like `--incremental` and additionally saves
the index back to disk after every video, so an interrupted run only loses the
file that was being processed.
"""
import json
import os

import pytest

from tests.test_incremental_index import _loaded, _two_videos, _vs
from vidsearch import cli


def test_resume_saves_after_every_video(tmp_path):
    _two_videos(tmp_path)
    out = tmp_path / "idx"
    vs = _vs()
    vs.add_path(str(tmp_path), save_to=str(out))
    # both videos' checkpoints must be on disk before the run finishes
    cfg = json.loads((out / "config.json").read_text())
    assert set(cfg["videos"]) == {str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")}
    assert (out / "vectors.npy").is_file()


def test_resume_restarts_from_partial_run(tmp_path, capsys):
    """A killed run that checkpointed video A; the resumed run skips A, indexes B."""
    _two_videos(tmp_path)
    out = tmp_path / "idx"
    a = tmp_path / "a.mp4"

    # first run dies after video A: it had saved the checkpoint, then the process died
    partial = _vs()
    partial.add_video(str(a))
    partial.save(str(out))

    # resumed run: load + resume over the whole folder
    resumed = _loaded(out)
    total = resumed.add_path(str(tmp_path), incremental=True, save_to=str(out))
    assert total == 2  # only B was actually decoded/indexed
    assert "skipping a.mp4 (already indexed, unchanged)" in capsys.readouterr().out
    assert [os.path.basename(p) for p in resumed.extractor.decoded] == ["b.mp4"]

    # and the final checkpoint knows both videos
    reloaded = _loaded(out, extract=False)
    assert set(reloaded.videos) == {str(a), str(tmp_path / "b.mp4")}


def test_resume_run_never_loses_completed_work(tmp_path):
    """Save-after-every-video: dying right after the first checkpoint keeps video A."""
    _two_videos(tmp_path)
    out = tmp_path / "idx"
    vs = _vs()
    original_save = vs.save
    saved = []

    def save_and_die(path):
        original_save(path)
        saved.append(path)
        if len(saved) == 1:
            raise KeyboardInterrupt  # the "kill" happens after the first checkpoint

    vs.save = save_and_die
    with pytest.raises(KeyboardInterrupt):
        vs.add_path(str(tmp_path), save_to=str(out))

    # the partial index on disk knows about video a; a resumed run only does B
    resumed = _loaded(out)
    assert str(tmp_path / "a.mp4") in resumed.videos
    assert resumed.add_path(str(tmp_path), incremental=True, save_to=str(out)) == 2


def test_cli_resume_implies_incremental_and_checkpoints(monkeypatch, tmp_path):
    calls = {}

    class _Recorder:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def add_path(self, path, workers=1, incremental=False, save_to=None, max_download_mb=2000):
            calls["add"] = {"path": path, "workers": workers, "incremental": incremental, "save_to": save_to}

        def save(self, out):
            pass

    monkeypatch.setattr(cli, "VidSearch", _Recorder)
    monkeypatch.setattr(cli, "_show_info", lambda *a, **k: None)
    out = tmp_path / "idx"
    cli.main(["index", str(tmp_path), "-o", str(out), "--resume"])
    assert calls["add"]["incremental"] is True
    assert calls["add"]["save_to"] == str(out)


def test_cli_resume_loads_existing_index(monkeypatch, tmp_path):
    """--resume with an existing index must load it, not build a fresh VidSearch."""
    loaded = {}

    class _Loaded:
        @classmethod
        def load(cls, path, load_encoder=True):
            loaded["load_used"] = True
            return super().__new__(cls)  # skip __init__ so no fresh build is recorded

        def add_path(self, path, workers=1, incremental=False, save_to=None, max_download_mb=2000):
            pass

        def save(self, out):
            pass

    class _Fresh(_Loaded):
        def __init__(self, **kwargs):
            loaded["fresh_init"] = True

    monkeypatch.setattr(cli, "VidSearch", _Fresh)
    monkeypatch.setattr(cli, "_show_info", lambda *a, **k: None)
    out = tmp_path / "idx"
    out.mkdir()
    (out / "config.json").write_text("{}")
    cli.main(["index", str(tmp_path), "--out", str(out), "--resume"])
    assert loaded.get("load_used") is True
    assert "fresh" not in loaded
