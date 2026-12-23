"""One custom line per search hit for `vidsearch search --format TEMPLATE`."""
import os
import string
from typing import Callable, Dict, Optional

# Field name -> what it holds. Documented in docs/cli/output.md.
FIELDS = {
    "time": "timestamp as m:ss or h:mm:ss",
    "seconds": "timestamp in seconds",
    "video": "video file name",
    "path": "full path or URL of the video",
    "score": "similarity score",
    "source": "what matched: visual, speech or screen",
    "text": "matching transcript or on-screen text (empty for visual hits)",
}


def check_template(template: str) -> None:
    """Fail with a clear one-line error if ``template`` is malformed or names an unknown field."""
    try:
        names = [name for _, name, _, _ in string.Formatter().parse(template) if name is not None]
    except ValueError as e:
        raise SystemExit(f"Invalid --format template {template!r}: {e}") from None
    for name in names:
        if name not in FIELDS:
            shown = f"'{{{name}}}'" if name else "'{}' (fields need a name)"
            raise SystemExit(f"Unknown field {shown} in --format. Valid fields: {', '.join(FIELDS)}")


def format_hit(hit: Dict, template: str, link: Optional[Callable[[str, str], str]] = None) -> str:
    """Render one hit with ``template``; ``link(path, name)`` makes the ``video`` field a clickable link."""
    path = hit["video"]
    name = os.path.basename(path)
    values = {
        "time": hit["time"],
        "seconds": hit["t"],
        "video": link(path, name) if link else name,
        "path": path,
        "score": hit["score"],
        "source": hit.get("source", "visual"),
        "text": hit.get("text") or "",
    }
    try:
        return template.format_map(values)
    except (ValueError, TypeError) as e:  # e.g. a numeric spec like {video:.2f} on a text field
        raise SystemExit(f"Invalid --format template {template!r}: {e}") from None
