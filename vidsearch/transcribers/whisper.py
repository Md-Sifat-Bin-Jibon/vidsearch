from typing import Optional

from ..registry import register_transcriber
from .base import Transcriber


@register_transcriber("whisper")
class WhisperTranscriber(Transcriber):
    """Speech-to-text with faster-whisper (CPU friendly). Install: pip install "vidsearch[speech]"."""

    def __init__(self, model: str = "base", device: str = "auto", language: Optional[str] = None):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise SystemExit('Speech search needs faster-whisper: pip install "vidsearch[speech]"') from e
        compute = "int8" if device in ("auto", "cpu") else "float16"
        self.model = WhisperModel(model, device=device, compute_type=compute)
        self.language = language

    def segments(self, path):
        segs, _ = self.model.transcribe(path, language=self.language, vad_filter=True)
        for seg in segs:
            text = seg.text.strip()
            if text:
                yield float(seg.start), float(seg.end), text
