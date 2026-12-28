from typing import Optional

import numpy as np

from ..cache import cache_dir as _cache_dir
from ..registry import register_transcriber
from .base import Transcriber


@register_transcriber("whisper")
class WhisperTranscriber(Transcriber):
    """Speech-to-text with faster-whisper (CPU friendly). Install: pip install "vidsearch[speech]"."""

    speech_source = "Whisper"

    def __init__(self, model: str = "base", device: str = "auto", language: Optional[str] = None,
                 cache_dir: str = None):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise SystemExit('Speech search needs faster-whisper: pip install "vidsearch[speech]"') from e
        compute = "int8" if device in ("auto", "cpu") else "float16"
        self.model = WhisperModel(model, device=device, compute_type=compute,
                                 download_root=_cache_dir("whisper", cache_dir))
        self.language = language

    def segments(self, path):
        audio = load_audio(path)
        if audio is None or audio.size == 0:
            return  # video has no audio track
        segs, _ = self.model.transcribe(audio, language=self.language, vad_filter=True)
        for seg in segs:
            text = seg.text.strip()
            if text:
                yield float(seg.start), float(seg.end), text


def load_audio(path: str, rate: int = 16000) -> Optional[np.ndarray]:
    """Decode a file's audio to mono float32 at `rate` Hz with PyAV.

    Done here instead of inside faster-whisper so we don't depend on its PyAV call
    signature (newer PyAV releases dropped arguments it passes). Returns None if there is no audio.
    """
    import av

    with av.open(path) as container:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        chunks = []
        for frame in container.decode(container.streams.audio[0]):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return None
    return np.concatenate(chunks).astype(np.float32) / 32768.0
