"""Speech from local subtitles or an explicit Whisper transcription."""
from argparse import Namespace
from typing import Optional

from ..remote import is_url
from ._shared import offer

ORDER = 40


def register(index, search) -> None:
    """Register speech options shared by the index and watch commands."""
    index.add_argument("--subtitles", choices=["auto", "off"], default="auto",
                       help="index matching .srt or .vtt files (default: auto, --transcribe takes priority)")
    index.add_argument("--transcribe", action="store_true",
                       help="also index speech with Whisper (needs vidsearch[speech])")
    whisper = index.add_argument("--whisper-model", default="base", help="tiny | base | small | medium | large-v3")
    whisper.completer = offer(["tiny", "base", "small", "medium", "large-v3"])
    index.add_argument("--language", help="force speech language, e.g. en, bn (default: auto-detect)")


def transcriber_options(args: Namespace) -> tuple[Optional[str], dict]:
    """Select the same speech source for index, resume and watch."""
    if args.transcribe:
        return "whisper", {k: v for k, v in {"model": args.whisper_model, "language": args.language}.items() if v}
    if args.subtitles == "auto" and not is_url(getattr(args, "path", "")):
        return "subtitles", {}
    return None, {}
