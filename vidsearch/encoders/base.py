from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np
from PIL import Image


class Encoder(ABC):
    """Maps images and text into the same L2-normalized vector space."""

    dim: Optional[int]  # set by the first encode call

    @abstractmethod
    def encode_images(self, images: List[Image.Image]) -> np.ndarray:
        """Return float32 array of shape (N, dim), L2-normalized."""

    @abstractmethod
    def encode_text(self, texts: List[str]) -> np.ndarray:
        """Return float32 array of shape (N, dim), L2-normalized."""
