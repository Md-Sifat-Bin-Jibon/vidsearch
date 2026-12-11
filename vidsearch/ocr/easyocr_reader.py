from typing import Optional, Sequence

import numpy as np

from ..cache import cache_dir as _cache_dir
from ..offline import is_offline
from ..registry import register_ocr
from .base import OCR


@register_ocr("easyocr")
class EasyOCRReader(OCR):
    """On-screen text with EasyOCR. Install: pip install "vidsearch[ocr]"."""

    def __init__(self, languages: Optional[Sequence[str]] = None, gpu: bool = False, min_conf: float = 0.4,
                 cache_dir: str = None):
        try:
            import easyocr
        except ImportError as e:
            raise SystemExit('On-screen text search needs EasyOCR: pip install "vidsearch[ocr]"') from e
        extra = {"download_enabled": False} if is_offline() else {}  # EasyOCR has its own downloader
        self.reader = easyocr.Reader(
            list(languages or ["en"]),
            gpu=gpu,
            verbose=False,
            model_storage_directory=_cache_dir("easyocr", cache_dir),
            **extra,
        )
        self.min_conf = min_conf

    def read(self, image):
        results = self.reader.readtext(np.asarray(image.convert("RGB")))
        return " ".join(text for _, text, conf in results if conf >= self.min_conf).strip()
