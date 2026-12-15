"""How frames are pulled out of a video."""
from ..registry import EXTRACTORS
from ._config import configurable
from ._shared import offer

ORDER = 30


def register(index, search) -> None:
    extractor = index.add_argument("--extractor", default="fixed_fps", help="fixed_fps | pyav | keyframes | scene")
    extractor.completer = offer(EXTRACTORS)
    index.add_argument("--workers", type=int, default=1, metavar="N",
                       help="decode several videos in parallel (default: 1 = serial)")
    configurable(index, "--fps", type=float, default=1.0)
