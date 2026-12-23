"""Which encoder and vector index back the search."""
from ..registry import ENCODERS, INDEXES
from ._config import configurable
from ._shared import offer

ORDER = 20


def register(index, search) -> None:
    # .completer is argcomplete's own dynamic attribute on an argparse Action.
    configurable(index, "--encoder", default="siglip", allowed=ENCODERS).completer = offer(ENCODERS)  # type: ignore[attr-defined]
    device = index.add_argument("--device", help="device for the encoder: cpu | cuda | mps (default: auto-detect)")
    device.completer = offer(["cpu", "cuda", "mps"])
    index.add_argument("--index", default="numpy", help="numpy | faiss | chroma").completer = offer(INDEXES)
    index.add_argument("--model", help="open_clip model name, e.g. ViT-SO400M-14-SigLIP-384 (more accurate, bigger)")
    index.add_argument("--pretrained", help="open_clip pretrained tag, e.g. webli")
