"""Speaker diarization plugins. Enable with --diarize (needs the vidsearch[diarize] extra)."""
from . import pyannote  # noqa: F401  (registers the plugin)
from .base import Diarizer, assign_speaker  # noqa: F401
