"""--batch-size and --fp16 flags, plus the frames/sec throughput report (issue #48)."""
import inspect
import json

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.encoders.siglip import SigLIPEncoder
from vidsearch.extractors.base import Extractor
from vidsearch.registry import register_encoder, register_extractor


@register_encoder("fake_bs_enc")
class BatchRecordingEncoder(Encoder):
    """Records the size of every encode_images batch; accepts fp16 like the real one."""

    def __init__(self, fp16: bool = False):
        self.fp16 = fp16
        self.sizes = []

    def encode_images(self, images):
        self.sizes.append(len(images))
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_encoder("fake_nofp16_enc")
class NoFp16Encoder(Encoder):
    """A third-party encoder that predates the fp16 flag."""

    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_extractor("fake_bs_frames")
class SevenFrameExtractor(Extractor):
    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        for i in range(7):
            yield i / self.fps, Image.new("RGB", (4, 4))


@register_extractor("fake_bs_empty")
class EmptyExtractor(Extractor):
    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        return iter(())


def test_batch_size_splits_batches():
    vs = VidSearch(encoder="fake_bs_enc", extractor="fake_bs_frames", batch_size=3)
    assert vs.add_video("a.mp4", verbose=False) == 7
    assert vs.encoder.sizes == [3, 3, 1]


def test_default_batch_size_unchanged():
    vs = VidSearch(encoder="fake_bs_enc", extractor="fake_bs_frames")
    vs.add_video("a.mp4")
    assert vs.batch_size == 32
    assert vs.encoder.sizes == [7]


def test_fps_report_in_indexed_line(capsys):
    vs = VidSearch(encoder="fake_bs_enc", extractor="fake_bs_frames")
    vs.add_video("a.mp4")
    out = capsys.readouterr().out
    assert "indexed 7 frames from a.mp4" in out
    assert "frames/sec" in out


def test_no_rate_report_for_zero_frames(capsys):
    vs = VidSearch(encoder="fake_bs_enc", extractor="fake_bs_empty")
    vs.add_video("empty.mp4")
    out = capsys.readouterr().out
    assert "indexed 0 frames from empty.mp4" in out
    assert "frames/sec" not in out


class _RecorderVidSearch:
    """Captures the kwargs the CLI passes to VidSearch."""

    last_kwargs = None

    def __init__(self, **kwargs):
        _RecorderVidSearch.last_kwargs = kwargs

    def add_path(self, path, exclude=None, workers=1, incremental=False, save_to=None):
        pass

    def save(self, out):
        pass


class _NoFp16VidSearch(_RecorderVidSearch):
    def __init__(self, **kwargs):
        if "fp16" in kwargs.get("encoder_kw", {}):
            raise TypeError("__init__() got an unexpected keyword argument 'fp16'")
        super().__init__(**kwargs)


def test_cli_flags_flow_to_vidsearch(monkeypatch):
    monkeypatch.setattr(cli, "VidSearch", _RecorderVidSearch)
    cli.main(["index", "x.mp4", "--batch-size", "8", "--fp16"])
    kw = _RecorderVidSearch.last_kwargs
    assert kw["batch_size"] == 8
    assert kw["encoder_kw"]["fp16"] is True


def test_cli_defaults_unchanged(monkeypatch):
    monkeypatch.setattr(cli, "VidSearch", _RecorderVidSearch)
    cli.main(["index", "x.mp4"])
    kw = _RecorderVidSearch.last_kwargs
    assert kw["batch_size"] == 32
    assert "fp16" not in kw["encoder_kw"]


def test_cli_rejects_nonpositive_batch_size():
    with pytest.raises(SystemExit) as e:
        cli.main(["index", "x.mp4", "--batch-size", "0"])
    assert "--batch-size must be >= 1" in str(e.value.code)


def test_cli_fp16_on_unsupported_encoder_is_one_liner(monkeypatch):
    monkeypatch.setattr(cli, "VidSearch", _NoFp16VidSearch)
    with pytest.raises(SystemExit) as e:
        cli.main(["index", "x.mp4", "--fp16"])
    assert "does not support --fp16" in str(e.value.code)


def test_fp16_persists_in_saved_config(tmp_path):
    vs = VidSearch(encoder="fake_bs_enc", extractor="fake_bs_frames", encoder_kw={"fp16": True})
    vs.add_video("a.mp4", verbose=False)
    vs.save(str(tmp_path))
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["encoder_kw"]["fp16"] is True


def test_siglip_encoder_accepts_fp16_kwarg():
    """The real encoder grew the fp16 param; check offline without instantiating torch."""
    params = inspect.signature(SigLIPEncoder.__init__).parameters
    assert "fp16" in params and params["fp16"].default is False
