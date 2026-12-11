"""Which encoder and vector index back the search."""
from ..registry import ENCODERS, INDEXES
from ._shared import offer

ORDER = 20


def register(index, search) -> None:
    index.add_argument("--encoder", default="siglip").completer = offer(ENCODERS)
    device = index.add_argument("--device", help="device for the encoder: cpu | cuda | mps (default: auto-detect)")
    device.completer = offer(["cpu", "cuda", "mps"])
    index.add_argument("--index", default="numpy", help="numpy | faiss | chroma").completer = offer(INDEXES)
    index.add_argument("--model", help="open_clip model name, e.g. ViT-SO400M-14-SigLIP-384 (more accurate, bigger)")
    index.add_argument("--pretrained", help="open_clip pretrained tag, e.g. webli")
    index.add_argument("--fp16-index", action="store_true",
                       help="store vectors as float16 on disk (about half the index size; "
                            "cast back to float32 when loading). Applies to the numpy and faiss backends")
