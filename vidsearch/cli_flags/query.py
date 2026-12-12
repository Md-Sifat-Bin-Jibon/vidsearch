"""Which hits come back and in what order."""
from typing import Optional

from ._shared import parse_time

ORDER = 70

def parse_weights(raw: Optional[str]) -> Optional[dict]:
    """Parse 'visual=1,speech=1,text=1' into {'visual': 1.0, 'speech': 1.0, 'text': 1.0}."""
    if not raw:
        return None
    weights = {}
    for part in raw.split(","):
        if "=" not in part:
            raise SystemExit(f"Invalid --weights '{part}': expected key=value (e.g. visual=1,speech=1,text=1)")
        k, v = part.split("=", 1)
        k = k.strip()
        if k not in ("visual", "speech", "text"):
            raise SystemExit(f"Unknown weight key '{k}': use visual, speech or text")
        try:
            val = float(v.strip())
        except ValueError:
            raise SystemExit(f"Weight for '{k}' must be a number, got '{v.strip()}'") from None
        if val < 0:
            raise SystemExit(f"Weight for '{k}' must be >=0, got {val:g}")
        weights[k] = val
    return weights


def register(index, search) -> None:
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--mode", default="auto", choices=["auto", "visual", "speech", "text", "hybrid"])
    search.add_argument("--sort", default="score", choices=["score", "time"],
                        help="sort results by score (default) or time (chronological)")
    search.add_argument("--video", dest="videos", action="append", metavar="NAME_OR_GLOB",
                        help="restrict results to matching videos, e.g. --video lecture1.mp4 "
                             "or --video 'lecture*' (repeat)")
    search.add_argument("--top-per-video", type=int, metavar="N", help="return at most N hits per video")
    search.add_argument("--window", type=float, default=3.0, metavar="SECONDS",
                        help="merge hits from the same video within SECONDS (default: 3)")
    search.add_argument("--from", dest="t_from", type=parse_time, metavar="TIME",
                        help="only show hits at/after TIME, e.g. 90 or 1:30")
    search.add_argument("--to", dest="t_to", type=parse_time, metavar="TIME",
                        help="only show hits at/before TIME, e.g. 300 or 5:00")
    search.add_argument("--weights", metavar="WEIGHTS",
                        help="hybrid weights as key=val, e.g. visual=1,speech=1,text=1")
