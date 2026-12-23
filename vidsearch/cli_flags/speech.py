"""Speech transcription with Whisper."""
from ._shared import offer

ORDER = 40


def register(index, search) -> None:
    index.add_argument("--transcribe", action="store_true",
                       help="also index speech with Whisper (needs vidsearch[speech])")
    index.add_argument("--diarize", action="store_true",
                       help="tag transcript segments with who is speaking, e.g. SPEAKER_00 "
                            "(needs --transcribe and vidsearch[diarize])")
    whisper = index.add_argument("--whisper-model", default="base", help="tiny | base | small | medium | large-v3")
    whisper.completer = offer(["tiny", "base", "small", "medium", "large-v3"])
    index.add_argument("--language", help="force speech language, e.g. en, bn (default: auto-detect)")
