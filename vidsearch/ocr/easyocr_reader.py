from typing import Optional, Sequence

import numpy as np

from ..registry import register_ocr
from .base import OCR


@register_ocr("easyocr")
class EasyOCRReader(OCR):
    """On-screen text with EasyOCR. Install: pip install "vidsearch[ocr]"."""

    def __init__(self, languages: Optional[Sequence[str]] = None, gpu: bool = False, min_conf: float = 0.4):
        try:
            import easyocr
        except ImportError as e:
            raise SystemExit('On-screen text search needs EasyOCR: pip install "vidsearch[ocr]"') from e
        self.reader = easyocr.Reader(list(languages or ["en"]), gpu=gpu, verbose=False)
        self.min_conf = min_conf

    def read(self, image):
        results = self.reader.readtext(np.asarray(image.convert("RGB")))
        return " ".join(text for _, text, conf in results if conf >= self.min_conf).strip()
