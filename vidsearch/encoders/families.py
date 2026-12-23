"""Encoder plugins for further open_clip model families (issue #47).

All families share the SigLIP encoder's open_clip pipeline: the same preprocessing,
the same L2-normalized float32 vectors, the same --device handling. They differ only
in the default model/pretrained checkpoint; --model/--pretrained still override any
other tag in these families.

Trade-offs (also in docs/cli.md):
- siglip (default): best CPU speed/accuracy balance for this tool's size.
- openai_clip: the original OpenAI CLIP ViT-L/14 - solid zero-shot baseline, 768-dim.
- eva02_clip: EVA02-E-14 - among the most accurate open_clip checkpoints, but ~4.7B
  parameters: it needs a decent GPU and produces 1024-dim vectors (bigger indexes).
"""
from typing import Optional

from ..registry import register_encoder
from .siglip import SigLIPEncoder


@register_encoder("openai_clip")
class OpenAICLIPEncoder(SigLIPEncoder):
    """The original OpenAI CLIP: ViT-L/14 with OpenAI's own weights."""

    def __init__(self, model: str = "ViT-L-14", pretrained: str = "openai", device: Optional[str] = None):
        super().__init__(model=model, pretrained=pretrained, device=device)


@register_encoder("eva02_clip")
class EVA02CLIPEncoder(SigLIPEncoder):
    """EVA02-E-14 (LAION-2B): top-tier accuracy, heavyweight - a GPU is strongly recommended."""

    def __init__(self, model: str = "EVA02-E-14", pretrained: str = "laion2b_s9b_b144k", device: Optional[str] = None):
        super().__init__(model=model, pretrained=pretrained, device=device)
