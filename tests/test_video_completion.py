"""Tab completion of `vidsearch search --video` from the names in an existing index."""
import json
import os
import sys
import types

import numpy as np
import pytest

from vidsearch import cli
from vidsearch.cli_flags.query import complete_videos, video_names
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.registry import register_encoder


@register_encoder("fake_vidnames_enc")
class FakeEncoder(Encoder):
    """Offline stand-in: completion never encodes, the index only needs some vectors."""

    def encode_images(self, images):
        return np.ones((len(images), 4), dtype="float32") / 2

    def encode_text(self, texts):
        return np.ones((len(texts), 4), dtype="float32") / 2


def _make_index(tmp_path, videos):
    """Save a real numpy index holding one frame of each video; return its directory."""
    db = str(tmp_path / "db")
    vs = VidSearch(encoder="fake_vidnames_enc")
    for v in videos:
        vs.index.add(np.ones((1, 4), dtype="float32") / 2, [{"video": v, "t": 0.0}])
        vs.videos[v] = {"size": 1, "mtime": 0.0}
    vs.save(db)
    return db


def _videos(tmp_path):
    return [
        str(tmp_path / "a" / "lec1.mp4"),
        str(tmp_path / "a" / "Intro.MP4"),
        str(tmp_path / "b" / "lec1.mp4"),  # same name in another folder: offered once
    ]


def test_offers_base_names_from_the_manifest(tmp_path):
    db = _make_index(tmp_path, _videos(tmp_path))
    assert video_names(db) == ["Intro.MP4", "lec1.mp4"]


def test_old_index_without_manifest_falls_back_to_metas(tmp_path):
    db = _make_index(tmp_path, _videos(tmp_path))
    config_path = os.path.join(db, "config.json")
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    del config["videos"]
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f)
    assert video_names(db) == ["Intro.MP4", "lec1.mp4"]


def test_metas_only_index_without_config(tmp_path):
    metas = [{"video": "/x/old.mp4", "t": 0}, {"video": "/x/old.mp4", "t": 1}]
    (tmp_path / "metas.json").write_text(json.dumps({"index": "numpy", "metas": metas}))
    assert video_names(str(tmp_path)) == ["old.mp4"]


def test_missing_index_offers_nothing(tmp_path):
    assert video_names(str(tmp_path / "nope")) == []


@pytest.mark.parametrize("config, metas", [
    ("{broken", None),                      # corrupt JSON
    (b"\xff\xfe{", None),                   # not UTF-8
    ('["a list"]', '["no wrapper dict"]'),  # valid JSON, wrong shapes
    ('{"videos": null}', '{"metas": {"not": "a list"}}'),
    ('{"videos": {}}', '{"metas": [1, null, {"video": 7}]}'),
])
def test_broken_index_offers_nothing(tmp_path, config, metas):
    path = tmp_path / "config.json"
    path.write_bytes(config) if isinstance(config, bytes) else path.write_text(config)
    if metas is not None:
        (tmp_path / "metas.json").write_text(metas)
    assert video_names(str(tmp_path)) == []


def test_completer_reads_db_flag(tmp_path):
    db = _make_index(tmp_path, _videos(tmp_path))
    assert complete_videos(prefix="", parsed_args=types.SimpleNamespace(db=db)) == ["Intro.MP4", "lec1.mp4"]


def test_completer_defaults_to_vidsearch_folder(tmp_path, monkeypatch):
    _make_index(tmp_path, _videos(tmp_path))
    os.rename(tmp_path / "db", tmp_path / ".vidsearch")
    monkeypatch.chdir(tmp_path)
    assert complete_videos(prefix="", parsed_args=types.SimpleNamespace(db=None)) == ["Intro.MP4", "lec1.mp4"]
    assert complete_videos() == ["Intro.MP4", "lec1.mp4"]


def test_video_flag_uses_the_completer(monkeypatch):
    """The --video option of `vidsearch search` is wired to complete_videos."""
    captured = []

    def autocomplete(parser):
        captured.append(parser)
        raise SystemExit(0)

    monkeypatch.setitem(sys.modules, "argcomplete", types.SimpleNamespace(autocomplete=autocomplete))
    with pytest.raises(SystemExit):
        cli.main(["info"])
    search = next(a for a in captured[0]._actions if a.dest == "cmd").choices["search"]
    video = next(a for a in search._actions if "--video" in a.option_strings)
    assert video.completer is complete_videos
