"""config.json carries a format_version and load() rejects a newer schema clearly (issue #108)."""
import json

import numpy as np
import pytest
from PIL import Image

from vidsearch.core import FORMAT_VERSION, VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.registry import register_encoder, register_extractor


@register_encoder("fake_fv_enc")
class FakeEncoder(Encoder):
    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_extractor("fake_fv_frames")
class FakeExtractor(Extractor):
    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        for i in range(3):
            yield i / self.fps, Image.new("RGB", (4, 4))


def _save_index(tmp_path):
    vs = VidSearch(encoder="fake_fv_enc", extractor="fake_fv_frames", fps=2.0)
    vs.add_video("a.mp4", verbose=False)
    vs.save(str(tmp_path))
    return str(tmp_path)


def _config(tmp_path):
    return json.loads((tmp_path / "config.json").read_text())


def test_saved_config_records_format_version(tmp_path):
    _save_index(tmp_path)
    assert _config(tmp_path)["format_version"] == FORMAT_VERSION == 1


def test_load_round_trip(tmp_path):
    vs = VidSearch.load(_save_index(tmp_path), load_encoder=False)
    assert vs.extractor_name == "fake_fv_frames"
    assert vs.fps == 2.0


def test_legacy_config_without_version_still_loads(tmp_path):
    """Pre-versioning indexes have no format_version key; they load as v1."""
    _save_index(tmp_path)
    cfg = _config(tmp_path)
    del cfg["format_version"]
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    vs = VidSearch.load(str(tmp_path), load_encoder=False)
    assert vs.extractor_name == "fake_fv_frames"


def test_older_version_still_loads(tmp_path):
    _save_index(tmp_path)
    cfg = _config(tmp_path)
    cfg["format_version"] = 0
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    VidSearch.load(str(tmp_path), load_encoder=False)  # nothing to migrate yet


def test_newer_version_fails_with_upgrade_hint(tmp_path):
    _save_index(tmp_path)
    cfg = _config(tmp_path)
    cfg["format_version"] = FORMAT_VERSION + 1
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as e:
        VidSearch.load(str(tmp_path), load_encoder=False)
    msg = str(e.value.code)
    assert "newer vidsearch" in msg
    assert f"format version {FORMAT_VERSION + 1}" in msg
    assert str(tmp_path) in msg
    assert "corrupted" not in msg  # not a corruption problem: an upgrade problem


def test_non_integer_version_reports_corruption(tmp_path):
    _save_index(tmp_path)
    cfg = _config(tmp_path)
    cfg["format_version"] = "one"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as e:
        VidSearch.load(str(tmp_path), load_encoder=False)
    assert "corrupted or incomplete" in str(e.value.code)


def test_float_version_reports_corruption(tmp_path):
    _save_index(tmp_path)
    cfg = _config(tmp_path)
    cfg["format_version"] = 1.5
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as e:
        VidSearch.load(str(tmp_path), load_encoder=False)
    assert "corrupted or incomplete" in str(e.value.code)


def test_boolean_version_reports_corruption(tmp_path):
    _save_index(tmp_path)
    cfg = _config(tmp_path)
    cfg["format_version"] = True  # bool is an int subclass; reject it anyway
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as e:
        VidSearch.load(str(tmp_path), load_encoder=False)
    assert "corrupted or incomplete" in str(e.value.code)
