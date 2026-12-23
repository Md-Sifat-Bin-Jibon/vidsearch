from typing import Optional

import numpy as np

from ..cache import cache_dir as _cache_dir
from ..registry import register_diarizer
from ..transcribers.whisper import load_audio  # the same PyAV mono-16kHz decoder whisper uses
from .base import Diarizer

try:
    import torch  # pyannote.audio always brings torch; absent only in mocked-pipeline tests
except ImportError:  # pragma: no cover
    torch = None


@register_diarizer("pyannote")
class PyannoteDiarizer(Diarizer):
    """Speaker turns with pyannote.audio (issue #52). Install: pip install "vidsearch[diarize]"."""

    MODEL = "pyannote/speaker-diarization-3.1"

    def __init__(self, model: str = MODEL, device: Optional[str] = None, cache_dir: str = None):
        try:
            from pyannote.audio import Pipeline
        except ImportError as e:
            raise SystemExit('Speaker diarization needs pyannote.audio: pip install "vidsearch[diarize]"') from e
        kwargs = {"cache_dir": _cache_dir("pyannote", cache_dir)}
        try:
            try:
                self.pipeline = Pipeline.from_pretrained(model, use_auth_token=True, **kwargs)
            except TypeError:  # newer pyannote.audio renamed use_auth_token to token
                self.pipeline = Pipeline.from_pretrained(model, token=True, **kwargs)
        except Exception as e:
            msg = str(e)
            if any(w in msg.lower() for w in ("auth", "401", "403", "token", "gated", "access")):
                raise SystemExit(
                    f"Could not load {model}: {msg}\n"
                    "pyannote models are gated: accept the terms on the model page, then run "
                    "`huggingface-cli login` or set the HF_TOKEN environment variable."
                ) from e
            raise
        self.device = device or ("cuda" if torch is not None and torch.cuda.is_available() else "cpu")
        if self.device != "auto" and torch is not None:
            self.pipeline.to(torch.device(self.device))

    def turns(self, path):
        # pyannote can read a waveform dict directly, so mp4/mkv/webm need no ffmpeg:
        # decode the audio track with PyAV, exactly like the whisper transcriber does.
        audio = load_audio(path)
        if audio is None or audio.size == 0:
            return  # video has no audio track
        if torch is not None:
            waveform = torch.from_numpy(audio).unsqueeze(0)  # (1, samples), mono float32 at 16 kHz
        else:  # only reachable in tests with a mocked pipeline (real installs always have torch)
            waveform = audio[np.newaxis, :]
        diarization = self.pipeline({"waveform": waveform, "sample_rate": 16000})
        for turn, _, label in diarization.itertracks(yield_label=True):
            yield float(turn.start), float(turn.end), label
