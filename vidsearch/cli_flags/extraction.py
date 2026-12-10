"""How frames are pulled out of a video."""
from ..registry import EXTRACTORS
from ._shared import offer

ORDER = 30


def register(index, search) -> None:
    extractor = index.add_argument("--extractor", default="fixed_fps", help="fixed_fps | pyav | keyframes")
    extractor.completer = offer(EXTRACTORS)
    index.add_argument("--workers", type=int, default=1, metavar="N",
                       help="decode several videos in parallel (default: 1 = serial)")
    index.add_argument("--batch-size", type=int, default=32, metavar="N",
                       help="frames encoded per forward pass (default: 32)")
    index.add_argument("--fp16", action="store_true",
                       help="run the encoder in half precision on CUDA (ignored on CPU)")
    index.add_argument("--fps", type=float, default=1.0)
