"""Apple's MobileCLIP family: fast image-text models aimed at CPU/mobile-scale indexing.

open_clip ships MobileCLIP-S1, S2 and B with the 'datacompdr' weights; S1 is the
fastest variant it carries (Apple's smaller S0 is not part of open_clip). Compared
with the default SigLIP ViT-B/16, the family trades a little accuracy for much
faster inference: the paper reports MobileCLIP-S2 is 2.3x faster than ViT-B/16
while more accurate (arXiv 2311.17049), and Apple reports the smallest sibling S0
matches ViT-B/16 zero-shot accuracy at 4.8x the speed. Measure the real gain on
your hardware with the frames/sec report in the `indexed N frames` line.
"""
from typing import Optional

from ..registry import register_encoder
from .siglip import SigLIPEncoder


@register_encoder("mobileclip")
class MobileCLIPEncoder(SigLIPEncoder):
    """MobileCLIP-S1 (datacompdr): the fastest MobileCLIP variant in open_clip."""

    def __init__(self, model: str = "MobileCLIP-S1", pretrained: str = "datacompdr", device: Optional[str] = None,
                 cache_dir: Optional[str] = None):
        super().__init__(model=model, pretrained=pretrained, device=device, cache_dir=cache_dir)
