import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.ocr.base import OCR
from vidsearch.registry import ENCODERS, register_encoder, register_extractor, register_ocr


@register_encoder("fake_ocr_enc")
class FakeEncoder(Encoder):
    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_extractor("fake_frames")
class FakeFrames(Extractor):
    """Ten 1-second frames; the frame index is stored in the red channel."""

    def __init__(self, fps=1.0):
        pass

    def frames(self, path):
        for t in range(10):
            yield float(t), Image.new("RGB", (4, 4), (t, 0, 0))


CAPTIONS = {0: "", 2: "FORTNITE is FREE", 4: "FORTNITE is FREE", 6: "$9 BILLION in 2 years", 8: "Thanks"}


@register_ocr("fake_ocr")
class FakeOCR(OCR):
    def __init__(self, **_):
        self.calls = []

    def read(self, image):
        t = image.getpixel((0, 0))[0]
        self.calls.append(t)
        return CAPTIONS.get(t, "")


def _vs():
    vs = VidSearch(encoder="fake_ocr_enc", extractor="fake_frames", ocr="fake_ocr", ocr_every=2.0)
    vs.add_video("/v.mp4", verbose=False)
    return vs


def test_ocr_runs_every_n_seconds_and_dedupes_repeats():
    vs = _vs()
    assert vs.ocr.calls == [0, 2, 4, 6, 8]
    assert [s["text"] for s in vs.screen_text.segments] == ["FORTNITE is FREE", "$9 BILLION in 2 years", "Thanks"]


def test_text_mode_finds_caption():
    res = _vs().search("9 billion", k=1, mode="text")
    assert res[0]["t"] == 6.0 and res[0]["source"] == "screen"


def test_hybrid_includes_screen_text():
    res = _vs().search("fortnite free", k=3)
    assert res[0]["source"] == "screen" and res[0]["t"] == 2.0


def test_screen_text_survives_save_load_and_cli(tmp_path, capsys, monkeypatch):
    _vs().save(str(tmp_path))
    monkeypatch.setitem(ENCODERS, "fake_ocr_enc", lambda: pytest.fail("OCR search loaded the encoder"))
    loaded = VidSearch.load(str(tmp_path))
    assert len(loaded.screen_text) == 3
    cli.main(["search", "billion", "--db", str(tmp_path), "--mode", "text", "-k", "1"])
    assert "BILLION" in capsys.readouterr().out
