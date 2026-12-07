"""A broken/partial .vidsearch folder must fail with one clear line, not a traceback (issue #109)."""
import json

import numpy as np
import pytest
from PIL import Image

from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.registry import register_encoder, register_extractor


@register_encoder("fake_val_enc")
class FakeEncoder(Encoder):
    """Offline stand-in: every frame maps to the same unit vector."""

    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_extractor("fake_val_frames")
class FakeExtractor(Extractor):
    """Offline stand-in: yield 3 tiny frames for any path, no video files needed."""

    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        for i in range(3):
            yield i / self.fps, Image.new("RGB", (4, 4))


def _save_index(tmp_path):
    vs = VidSearch(encoder="fake_val_enc", extractor="fake_val_frames", fps=2.0)
    vs.add_video("a.mp4", verbose=False)
    vs.save(str(tmp_path))
    return str(tmp_path)


def _expect_corrupted(tmp_path):
    """Assert loading the folder at tmp_path exits with the one-liner from load()."""
    with pytest.raises(SystemExit) as e:
        VidSearch.load(str(tmp_path), load_encoder=False)
    assert "corrupted or incomplete" in str(e.value.code)
    assert str(tmp_path) in str(e.value.code)


def test_valid_index_still_loads(tmp_path):
    vs = VidSearch.load(_save_index(tmp_path), load_encoder=False)
    assert vs.extractor_name == "fake_val_frames"
    assert vs.encoder is None


def test_truncated_config_json(tmp_path):
    _save_index(tmp_path)
    (tmp_path / "config.json").write_text('{"encoder": "fake_val_enc", "ind')
    _expect_corrupted(tmp_path)


def test_config_json_not_an_object(tmp_path):
    _save_index(tmp_path)
    (tmp_path / "config.json").write_text("[1, 2, 3]")
    _expect_corrupted(tmp_path)


def test_config_json_missing_index_key(tmp_path):
    _save_index(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    del cfg["index"]
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    _expect_corrupted(tmp_path)


def test_unknown_index_backend(tmp_path):
    _save_index(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["index"] = "sqlite5"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    _expect_corrupted(tmp_path)


def test_unknown_encoder(tmp_path):
    _save_index(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["encoder"] = "nope_clip"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    _expect_corrupted(tmp_path)


def test_partial_index_missing_vectors(tmp_path):
    _save_index(tmp_path)
    (tmp_path / "vectors.npy").unlink()
    _expect_corrupted(tmp_path)


def test_corrupted_vectors_file(tmp_path):
    _save_index(tmp_path)
    (tmp_path / "vectors.npy").write_bytes(b"not an npy file at all")
    _expect_corrupted(tmp_path)


def test_broken_metas_json(tmp_path):
    _save_index(tmp_path)
    (tmp_path / "metas.json").write_text('{"metas": [')
    _expect_corrupted(tmp_path)


def test_transcript_missing_segments_key(tmp_path):
    _save_index(tmp_path)
    (tmp_path / "transcript.json").write_text('{"no_segments_key": true}')
    _expect_corrupted(tmp_path)


def test_transcript_not_a_json_object(tmp_path):
    _save_index(tmp_path)
    (tmp_path / "screen_text.json").write_text('"just a string"')
    _expect_corrupted(tmp_path)
