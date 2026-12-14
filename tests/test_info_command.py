"""Tests for the `vidsearch info` command (issue #38)."""
import numpy as np
import pytest

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


def _saved_index(tmp_path):
    """Save a small index offline, without ever touching the encoder."""
    vs = VidSearch.__new__(VidSearch)
    vs.encoder_name, vs.index_name = "siglip", "numpy"
    vs.encoder_kw = {"model": "ViT-B-16-SigLIP"}
    vs.extractor_name, vs.fps = "fixed_fps", 1.0
    vs.index = NumpyIndex()
    vs.index.add(
        np.eye(3, dtype="float32"),
        [
            {"video": "/v/lecture.mp4", "t": 0.0},
            {"video": "/v/lecture.mp4", "t": 1.0},
            {"video": "/v/clip.mp4", "t": 10.0},
        ],
    )
    vs.transcript = TranscriptIndex()
    vs.transcript.add("/v/lecture.mp4", 0.0, 1.0, "hello world")
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    vs.videos = {}
    vs.save(str(tmp_path))
    return tmp_path


def test_info_prints_summary(tmp_path, capsys):
    cli.main(["info", "--db", str(_saved_index(tmp_path))])
    out = capsys.readouterr().out
    assert "encoder         siglip (model=ViT-B-16-SigLIP)" in out
    assert "index backend   numpy" in out
    assert "extractor       fixed_fps @ 1 fps" in out
    assert "frames          3" in out
    assert "videos          2" in out
    assert "speech          1 segments" in out
    assert "on-screen text  0 segments" in out
    assert "size on disk" in out


def test_info_lists_videos_with_frame_spans(tmp_path, capsys):
    cli.main(["info", "--db", str(_saved_index(tmp_path))])
    out = capsys.readouterr().out
    assert "lecture.mp4" in out and "clip.mp4" in out
    assert "0:10" in out  # span end of clip.mp4
    assert "2 frames" in out and "1 frames" in out


def test_info_on_missing_index_fails_clearly(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["info", "--db", str(tmp_path / "does-not-exist")])


def test_index_metas_supports_both_backend_shapes():
    class _FakeCollection:
        def get(self, include=None):
            assert include == ["metadatas"]
            return {"metadatas": [{"video": "/v/x.mp4", "t": 0.0}]}

    class _FakeChromaIndex:
        _collection = _FakeCollection()

    assert cli._index_metas(_FakeChromaIndex()) == [{"video": "/v/x.mp4", "t": 0.0}]
    assert cli._index_metas(NumpyIndex()) == []


def test_info_config_path(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "user"))
    cmd = ["info", "--db", str(_saved_index(tmp_path))]
    cli.main(cmd)
    assert "config          (none)" in capsys.readouterr().out
    path = tmp_path / ".vidsearch.toml"
    path.write_text("[search]\nk = 10")
    cli.main(cmd)
    assert f"config          {path}" in capsys.readouterr().out
