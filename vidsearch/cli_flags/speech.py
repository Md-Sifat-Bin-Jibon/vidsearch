"""Speech transcription with Whisper."""
from ._shared import offer

ORDER = 40


def register(index, search) -> None:
    index.add_argument("--transcribe", action="store_true",
                       help="also index speech with Whisper (needs vidsearch[speech])")
    whisper = index.add_argument("--whisper-model", default="base", help="tiny | base | small | medium | large-v3")
    whisper.completer = offer(["tiny", "base", "small", "medium", "large-v3"])
    index.add_argument("--language", help="force speech language, e.g. en, bn (default: auto-detect)")
    index.add_argument("--semantic", action="store_true",
                       help="also embed speech segments so search matches by meaning, e.g. 'money' finds "
                            "'nine billion dollars' (needs vidsearch[semantic])")
