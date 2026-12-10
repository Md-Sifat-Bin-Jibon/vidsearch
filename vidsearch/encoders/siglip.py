from typing import List

import numpy as np

from ..cache import cache_dir as _cache_dir
from ..registry import register_encoder
from .base import Encoder


@register_encoder("siglip")
class SigLIPEncoder(Encoder):
    def __init__(self, model: str = "ViT-B-16-SigLIP", pretrained: str = "webli", device: str = None,
                 cache_dir: str = None, fp16: bool = False):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained,
                                                     cache_dir=_cache_dir("open_clip", cache_dir))
        self.model = self.model.to(self.device).eval()
        # Half precision is a CUDA-only speedup (~2x on GPU); CPU stays float32.
        # Vectors still come out L2-normalized float32 via _norm().
        self.fp16 = bool(fp16) and self.device == "cuda"
        if self.fp16:
            self.model.half()
        self.tokenizer = open_clip.get_tokenizer(model)
        self.dim = None  # set on first encode

    def _norm(self, x):
        x = x / x.norm(dim=-1, keepdim=True)
        return x.cpu().numpy().astype("float32")

    def encode_images(self, images) -> np.ndarray:
        batch = self.torch.stack([self.preprocess(im) for im in images]).to(self.device)
        if self.fp16:
            batch = batch.half()  # match the model's dtype or the CUDA kernels refuse to run
        with self.torch.no_grad():
            out = self._norm(self.model.encode_image(batch))
        self.dim = out.shape[1]
        return out

    def encode_text(self, texts: List[str]) -> np.ndarray:
        tok = self.tokenizer(texts).to(self.device)
        with self.torch.no_grad():
            out = self._norm(self.model.encode_text(tok))
        self.dim = out.shape[1]
        return out
