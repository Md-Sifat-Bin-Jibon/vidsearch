import json
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest
from PIL import Image

from vidsearch.cli import main
from vidsearch.encoders.base import Encoder
from vidsearch.registry import ENCODERS


class _ColorEncoder(Encoder):
    """Embed frames and color names as one-hot RGB vectors."""

    dim = 3
    _vectors = np.eye(3, dtype=np.float32)

    def encode_images(self, images: List[Image.Image]) -> np.ndarray:
        """Use the dominant RGB channel of each decoded frame."""
        channels = [np.asarray(image).mean(axis=(0, 1)).argmax() for image in images]
        return self._vectors[channels]

    def encode_text(self, texts: List[str]) -> np.ndarray:
        """Map each color name to its RGB channel."""
        colors = ("red", "green", "blue")
        return self._vectors[[colors.index(text) for text in texts]]


def test_cli_indexes_and_searches_synthetic_video(tmp_path, monkeypatch, capsys):
    video = tmp_path / "three colors.avi"
    db = tmp_path / "saved index"
    monkeypatch.setitem(ENCODERS, "test-color", _ColorEncoder)

    # Four frames per second, with one second each of blue, red and green (OpenCV BGR).
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (32, 32))
    try:
        assert writer.isOpened(), "OpenCV could not create the MJPG test video"
        for color in [(255, 0, 0), (0, 0, 255), (0, 255, 0)]:
            frame = np.full((32, 32, 3), color, dtype=np.uint8)
            for _ in range(4):
                writer.write(frame)
    finally:
        writer.release()

    main(["index", str(video), "--encoder", "test-color", "--fps", "1", "--out", str(db)])
    capsys.readouterr()

    # Disable time merging and request an extra hit so oversampling cannot go unnoticed.
    for query, timestamp, display_time in [("blue", 0, "0:00"), ("red", 1, "0:01"), ("green", 2, "0:02")]:
        main(["search", query, "--db", str(db), "--window", "0", "-k", "4", "--json"])
        hits = json.loads(capsys.readouterr().out)

        assert sorted(hit["t"] for hit in hits) == pytest.approx([0, 1, 2])
        assert all(Path(hit["video"]).resolve() == video.resolve() for hit in hits)
        assert hits[0]["t"] == pytest.approx(timestamp)
        assert hits[0]["time"] == display_time
        assert hits[0]["score"] > hits[1]["score"]
