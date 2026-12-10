"""On-screen text with EasyOCR."""

ORDER = 50


def register(index, search) -> None:
    index.add_argument("--ocr", action="store_true",
                       help="also index on-screen text with EasyOCR (needs vidsearch[ocr])")
    index.add_argument("--ocr-langs", default="en", help="comma-separated EasyOCR languages, e.g. en,bn")
    index.add_argument("--ocr-every", type=float, default=2.0, help="seconds between OCR'd frames")
