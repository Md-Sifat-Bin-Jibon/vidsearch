"""How frames are pulled out of a video."""
from ..registry import EXTRACTORS
from ._shared import offer

ORDER = 30


def register(index, search) -> None:
    extractor = index.add_argument("--extractor", default="fixed_fps", help="fixed_fps | pyav | keyframes")
    extractor.completer = offer(EXTRACTORS)
    index.add_argument("--workers", type=int, default=1, metavar="N",
                       help="decode several videos in parallel (default: 1 = serial)")
    index.add_argument("--dedup", type=float, default=0.0, metavar="SIM",
                       help="drop frames whose embedding similarity to the previous kept frame is above SIM "
                            "(e.g. 0.98); 0 keeps every frame")
    index.add_argument("--fps", type=float, default=1.0)
