"""Incremental indexing: a per-video manifest plus --incremental (issue #20).

Re-running `vidsearch index` must not re-encode everything: every fully indexed
video is recorded in config.json with its size and mtime, `--incremental` skips
the unchanged ones, and new or changed files are appended to the existing index.
"""
import json
import os

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.ones(4, dtype="float32") for _ in texts]

    def encode_images(self, imgs):
        return np.zeros((len(imgs), 4), dtype="float32")


class _CountingExtractor:
    """Two frames per video; remembers which files it decoded."""

    def __init__(self):
        self.decoded = []

    def frames(self, path):
        self.decoded.append(path)
        yield 0.0, Image.new("RGB", (4, 4))
        yield 1.0, Image.new("RGB", (4, 4))


def _vs() -> VidSearch:
    vs = VidSearch.__new__(VidSearch)
    vs.encoder_name, vs.index_name = "siglip", "numpy"  # save() needs the config attrs too
    vs.encoder_kw = {}
    vs.extractor_name, vs.fps = "fixed_fps", 1.0
    vs.encoder = _StubEncoder()
    vs.extractor = _CountingExtractor()
    vs.batch_size = 32
    vs.index = NumpyIndex()
    vs.transcriber = None
    vs.transcript = TranscriptIndex()
    vs.ocr = None
    vs.ocr_every = 2.0
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    vs.videos = {}
    vs.semantic_model = None  # --semantic is off in these tests
    return vs


def _two_videos(tmp_path):
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).write_bytes(b"junk")


def _loaded(idx, extract=True) -> VidSearch:
    """Round-trip through the real save/load with no model download."""
    vs = VidSearch.load(str(idx), load_encoder=False)  # metadata-only load
    if extract:
        vs.encoder = _StubEncoder()  # config.json names the real siglip encoder
        vs.extractor = _CountingExtractor()
    return vs


def test_manifest_recorded_and_saved(tmp_path):
    _two_videos(tmp_path)
    vs = _vs()
    vs.add_path(str(tmp_path))
    vs.save(str(tmp_path / "idx"))

    cfg = json.loads((tmp_path / "idx" / "config.json").read_text())
    assert set(cfg["videos"]) == {str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")}
    rec = cfg["videos"][str(tmp_path / "a.mp4")]
    assert rec["size"] == (tmp_path / "a.mp4").stat().st_size
    assert rec["mtime"] == (tmp_path / "a.mp4").stat().st_mtime


def test_incremental_run_skips_unchanged(tmp_path, capsys):
    _two_videos(tmp_path)
    vs = _vs()
    vs.add_path(str(tmp_path))
    vs.save(str(tmp_path / "idx"))

    vs2 = _loaded(tmp_path / "idx")
    assert vs2.add_path(str(tmp_path), incremental=True) == 0
    assert vs2.extractor.decoded == []
    out = capsys.readouterr().out
    assert "skipping a.mp4 (already indexed, unchanged)" in out
    assert "skipping b.mp4 (already indexed, unchanged)" in out


def test_without_flag_reindexes_everything(tmp_path):
    _two_videos(tmp_path)
    vs = _vs()
    vs.add_path(str(tmp_path))
    vs.save(str(tmp_path / "idx"))

    vs2 = _loaded(tmp_path / "idx")
    assert vs2.add_path(str(tmp_path)) == 4  # default behaviour is unchanged
    assert len(vs2.extractor.decoded) == 2


def test_changed_file_is_reindexed_others_skipped(tmp_path, capsys):
    _two_videos(tmp_path)
    vs = _vs()
    vs.add_path(str(tmp_path))
    vs.save(str(tmp_path / "idx"))

    a = tmp_path / "a.mp4"
    os.utime(a, (a.stat().st_atime + 10, a.stat().st_mtime + 10))

    vs2 = _loaded(tmp_path / "idx")
    assert vs2.add_path(str(tmp_path), incremental=True) == 2
    assert vs2.extractor.decoded == [str(a)]
    skips = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("skipping")]
    assert skips == ["skipping b.mp4 (already indexed, unchanged)"]  # only b was skipped


def test_single_file_incremental_skip(tmp_path, capsys):
    _two_videos(tmp_path)
    vs = _vs()
    vs.add_path(str(tmp_path / "a.mp4"))
    vs.save(str(tmp_path / "idx"))

    vs2 = _loaded(tmp_path / "idx")
    assert vs2.add_path(str(tmp_path / "a.mp4"), incremental=True) == 0
    assert vs2.extractor.decoded == []
    assert "skipping a.mp4 (already indexed, unchanged)" in capsys.readouterr().out

    vs3 = _loaded(tmp_path / "idx")
    assert vs3.add_path(str(tmp_path / "a.mp4")) == 2  # without the flag it re-indexes


def test_new_file_is_appended_on_incremental_run(tmp_path):
    _two_videos(tmp_path)
    vs = _vs()
    vs.add_path(str(tmp_path))
    vs.save(str(tmp_path / "idx"))

    (tmp_path / "c.mp4").write_bytes(b"junk")
    vs2 = _loaded(tmp_path / "idx")
    assert vs2.add_path(str(tmp_path), incremental=True) == 2  # only c.mp4 decoded
    assert vs2.extractor.decoded == [str(tmp_path / "c.mp4")]
    assert str(tmp_path / "a.mp4") in vs2.videos  # old manifest entries survive the load


def test_old_index_without_manifest_loads(tmp_path):
    _two_videos(tmp_path)
    vs = _vs()
    vs.add_path(str(tmp_path))
    vs.save(str(tmp_path / "idx"))
    cfg = json.loads((tmp_path / "idx" / "config.json").read_text())
    del cfg["videos"]  # simulate an index written before this feature
    (tmp_path / "idx" / "config.json").write_text(json.dumps(cfg))

    vs2 = _loaded(tmp_path / "idx")
    assert vs2.videos == {}
    assert vs2.add_path(str(tmp_path), incremental=True) == 4  # everything indexed


def test_corrupt_manifest_is_rejected(tmp_path):
    _two_videos(tmp_path)
    vs = _vs()
    vs.add_path(str(tmp_path))
    vs.save(str(tmp_path / "idx"))
    cfg = json.loads((tmp_path / "idx" / "config.json").read_text())
    cfg["videos"] = "oops"
    (tmp_path / "idx" / "config.json").write_text(json.dumps(cfg))

    with pytest.raises(SystemExit, match="corrupted"):
        VidSearch.load(str(tmp_path / "idx"))


def test_failed_video_is_not_recorded_in_manifest(tmp_path, capsys):
    (tmp_path / "good.mp4").write_bytes(b"junk")

    class _BrokenExtractor(_CountingExtractor):
        def frames(self, path):
            raise SystemExit(f"Could not open video: {path}")

    vs = _vs()
    vs.extractor = _BrokenExtractor()
    assert vs.add_path(str(tmp_path)) == 0
    assert vs.videos == {}  # nothing recorded, so an incremental rerun retries it


def _fake_vs_cls(calls, loaded):
    class FakeVidSearch:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def add_path(self, path, workers=1, incremental=False, save_to=None):
            calls["incremental"] = incremental

        def save(self, path):
            calls["out"] = path

        @classmethod
        def load(cls, path, load_encoder=True):
            calls["loaded"] = path
            return cls.__new__(cls)  # no __init__: keep it free of constructor side effects

    return FakeVidSearch


def test_cli_incremental_loads_existing_index(monkeypatch, tmp_path):
    calls = {}
    (tmp_path / "config.json").write_text("{}")  # an index already exists in --out
    monkeypatch.setattr(cli, "VidSearch", _fake_vs_cls(calls, None))
    cli.main(["index", "videos/", "-o", str(tmp_path), "--incremental"])
    assert calls["incremental"] is True
    assert calls["loaded"] == str(tmp_path)
    assert calls["out"] == str(tmp_path)
    assert "init" not in calls  # the saved settings are reused, no fresh VidSearch(...)


def test_cli_default_build_does_not_load(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(cli, "VidSearch", _fake_vs_cls(calls, None))
    cli.main(["index", "videos/", "-o", str(tmp_path / "fresh")])
    assert calls["incremental"] is False
    assert "loaded" not in calls  # fresh VidSearch(...) built instead of load()
    assert "init" in calls
