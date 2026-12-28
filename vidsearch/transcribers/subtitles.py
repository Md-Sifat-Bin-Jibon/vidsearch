"""Use same-stem SRT or WebVTT captions in the speech index."""
import html
import logging
import math
import re
from itertools import groupby
from pathlib import Path
from typing import Iterator, Tuple

from ..registry import register_transcriber
from .base import Transcriber

log = logging.getLogger(__name__)
_TIME = r"(?:\d{2,}:)?[0-5]\d:[0-5]\d[,.]\d{3}"
_TIMING = re.compile(rf"({_TIME})\s+-->\s+({_TIME})(?:\s+.*)?")
_TAG = re.compile(rf"</?(?:b|i|u|c|v|lang|ruby|rt|font)(?:[.\s][^>]*)?>|<{_TIME}>", re.I)


def _seconds(timestamp: str) -> float:
    parts = timestamp.replace(",", ".").split(":")
    hours = float(parts[0]) if len(parts) == 3 else 0
    return hours * 3600 + int(parts[-2]) * 60 + float(parts[-1])


def _cues(content: str) -> Iterator[Tuple[float, float, str]]:
    for nonempty, lines in groupby(content.splitlines(), lambda line: bool(line.strip())):
        if not nonempty:
            continue
        first = next(lines).strip()
        if first.split()[0] in {"WEBVTT", "NOTE", "STYLE", "REGION"}:
            continue
        # A cue may start with a sequence number or an arbitrary WebVTT identifier.
        timing = first if "-->" in first else next(lines, "").strip()
        match = _TIMING.fullmatch(timing)
        if not match:
            continue
        start, end = map(_seconds, match.groups())
        text = html.unescape(_TAG.sub("", " ".join(line.strip() for line in lines))).strip()
        if text and start < end and math.isfinite(end):
            yield start, end, text


@register_transcriber("subtitles")
class SubtitleTranscriber(Transcriber):
    """Read local cue times and text without loading a speech model."""

    def segments(self, path: str) -> Iterator[Tuple[float, float, str]]:
        """Prefer SRT when both subtitle formats are available."""
        for suffix, source in ((".srt", "SRT"), (".vtt", "WebVTT")):
            sidecar = Path(path).with_suffix(suffix)
            if sidecar.is_file():
                try:
                    content = sidecar.read_text(encoding="utf-8-sig")
                except (OSError, UnicodeError) as exc:
                    log.warning("Cannot read subtitles from %s: %s", sidecar, exc)
                    return
                self.speech_source = source
                yield from _cues(content)
                return
