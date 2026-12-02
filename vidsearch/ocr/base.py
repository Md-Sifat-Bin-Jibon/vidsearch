from abc import ABC, abstractmethod

from PIL import Image


class OCR(ABC):
    """Reads on-screen text from a single frame."""

    @abstractmethod
    def read(self, image: Image.Image) -> str:
        """Return all text found in the image, joined by spaces ("" if none)."""
