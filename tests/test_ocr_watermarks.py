"""Persistent on-screen watermarks must not pollute text search (issue #29)."""
import numpy as np
from PIL import Image

from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.ocr.base import OCR
from vidsearch.registry import register_encoder, register_extractor, register_ocr

WATERMARK = "CONSOLE WARS #6"
TEXTS = [f"{WATERMARK} boss fight", f"{WATERMARK} intro", f"{WATERMARK} outro",
         f"{WATERMARK} credits", f"{WATERMARK} speedrun"]


@register_encoder("fake_wm_enc")
class FakeEncoder(Encoder):
    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_extractor("fake_wm_frames")
class FakeExtractor(Extractor):
    """5 frames at 0s..4s so ocr_every=1.0 OCRs every one of them."""

    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        for i in range(5):
            yield i / self.fps, Image.new("RGB", (4, 4))


@register_ocr("fake_wm_ocr")
class QueueOCR(OCR):
    """Returns the queued texts in order, one per OCR'd frame."""

    texts = []

    def read(self, image) -> str:
        return QueueOCR.texts.pop(0) if QueueOCR.texts else ""


def _vs() -> VidSearch:
    QueueOCR.texts = list(TEXTS)
    return VidSearch(encoder="fake_wm_enc", extractor="fake_wm_frames",
                     ocr="fake_wm_ocr", ocr_every=1.0)


def test_add_video_strips_recurring_watermark_words(tmp_path):
    vs = _vs()
    vs.add_video(str(tmp_path / "wars.mp4"), verbose=False)

    segs = vs.screen_text.segments
    assert len(segs) == 5  # distinct captions: none collapsed by consecutive-dedup
    for s in segs:
        words = s["text"].lower().split()
        assert "console" not in words and "wars" not in words and "6" not in words
    assert {s["text"] for s in segs} == {"boss fight", "intro", "outro", "credits", "speedrun"}


def test_watermark_query_finds_nothing_but_content_query_does(tmp_path):
    vs = _vs()
    vs.add_video(str(tmp_path / "wars.mp4"), verbose=False)

    assert vs.screen_text.search("console wars", k=5) == []
    hits = vs.screen_text.search("boss", k=5)
    assert hits and "boss fight" in hits[0][1]["text"]


def test_word_below_threshold_is_kept(tmp_path):
    # "alpha" appears in 3 of 5 segments = 0.6, which is NOT > share=0.6
    texts = ["alpha beta", "alpha gamma", "delta epsilon", "zeta eta", "theta iota"]
    QueueOCR.texts = list(texts)
    vs = VidSearch(encoder="fake_wm_enc", extractor="fake_wm_frames",
                   ocr="fake_wm_ocr", ocr_every=1.0)
    vs.add_video(str(tmp_path / "keep.mp4"), verbose=False)

    assert len(vs.screen_text.segments) == 5
    assert all("alpha" in s["text"] for s in vs.screen_text.segments[:2])


def test_min_segments_guard_protects_short_captions(tmp_path):
    # only 2 distinct segments: a shared word must NOT be treated as a watermark
    QueueOCR.texts = ["LIVE panel discussion", "LIVE panel questions", "", "", ""]
    vs = VidSearch(encoder="fake_wm_enc", extractor="fake_wm_frames",
                   ocr="fake_wm_ocr", ocr_every=1.0)
    vs.add_video(str(tmp_path / "short.mp4"), verbose=False)

    segs = [s for s in vs.screen_text.segments if s["text"]]
    assert len(segs) == 2
    assert all("LIVE" in s["text"] for s in segs)


def test_segment_that_was_only_watermark_is_dropped(tmp_path):
    # adjacent duplicate watermark texts are collapsed by the consecutive-dedup,
    # so the surviving sequence is [WATERMARK, "boss fight", WATERMARK]:
    # watermark words are in 2 of 3 segments (> 0.6) and the two pure-watermark
    # segments must vanish once their only words are removed
    QueueOCR.texts = [WATERMARK, WATERMARK, "boss fight", WATERMARK, WATERMARK]
    vs = VidSearch(encoder="fake_wm_enc", extractor="fake_wm_frames",
                   ocr="fake_wm_ocr", ocr_every=1.0)
    vs.add_video(str(tmp_path / "mixed.mp4"), verbose=False)

    texts = [s["text"] for s in vs.screen_text.segments]
    assert texts == ["boss fight"]


def test_filter_only_touches_the_given_video(tmp_path):
    vs = _vs()
    vs.screen_text.add("/other/video.mp4", 0.0, 1.0, WATERMARK)  # same watermark on another video

    vs._drop_watermark_words(str(tmp_path / "wars.mp4"))

    other = [s for s in vs.screen_text.segments if s["video"] == "/other/video.mp4"]
    assert other and other[0]["text"] == WATERMARK  # untouched
