import json

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.registry import register_encoder


@register_encoder("fake_img")
class FakeEncoder(Encoder):
    """Offline stand-in: vector = mean RGB of each pixel, L2-normalized."""

    def encode_images(self, images):
        vecs = np.array([np.asarray(im, dtype="float32").mean(axis=(0, 1)) for im in images])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return (vecs / np.maximum(norms, 1e-8)).astype("float32")

    def encode_text(self, texts):
        raise NotImplementedError("image search never calls encode_text")


def _make_indexed(tmp_path):
    """Index two solid-color frames (red at t=1, blue at t=9); return VidSearch + query image."""
    red = Image.new("RGB", (8, 8), (255, 0, 0))
    blue = Image.new("RGB", (8, 8), (0, 0, 255))
    vs = VidSearch(encoder="fake_img")
    for t, img in ((1.0, red), (9.0, blue)):
        vs.index.add(vs.encoder.encode_images([img]), [{"video": "/v.mp4", "t": t}])
    query = tmp_path / "query.png"
    red.save(query)
    return vs, str(query)


def test_search_image_ranks_matching_frame_first(tmp_path):
    vs, query = _make_indexed(tmp_path)
    res = vs.search_image(query, k=2)
    assert res[0]["t"] == 1.0
    assert res[0]["video"] == "/v.mp4"
    assert res[0]["time"] == "0:01"
    assert res[0]["score"] > res[1]["score"]


def test_search_image_respects_k(tmp_path):
    vs, query = _make_indexed(tmp_path)
    assert len(vs.search_image(query, k=1)) == 1


def test_cli_image_and_query_rejected(monkeypatch, tmp_path):
    query_img = tmp_path / "q.png"
    Image.new("RGB", (4, 4)).save(query_img)
    with pytest.raises(SystemExit, match="not both"):
        cli.main(["search", "a cat", "--image", str(query_img)])


def test_cli_missing_image_file(tmp_path):
    with pytest.raises(SystemExit, match="File not found"):
        cli.main(["search", "--image", str(tmp_path / "nope.jpg")])


def test_cli_routes_to_search_image(monkeypatch, tmp_path):
    query_img = tmp_path / "q.png"
    Image.new("RGB", (4, 4)).save(query_img)
    called = {}

    class Stub:
        def search_image(self, path, k, videos=None, window=3.0, t_min=None, t_max=None, sort="score"):
            called.update(path=path, k=k, videos=videos)
            return [{"score": 1.0, "video": "/v.mp4", "t": 2.0, "time": "0:02"}]

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, db: Stub()))
    cli.main(["search", "--image", str(query_img), "-k", "3"])
    assert called == {"path": str(query_img), "k": 3, "videos": None}


def test_search_image_rejects_broken_file(tmp_path):
    vs, _ = _make_indexed(tmp_path)
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")

    with pytest.raises(SystemExit, match="broken.jpg"):
        vs.search_image(str(broken))


def test_cli_image_caps_hits_per_video(tmp_path, monkeypatch, capsys):
    vs, query = _make_indexed(tmp_path)
    monkeypatch.setattr(VidSearch, "load", lambda *args, **kwargs: vs)
    cli.main(["search", "--image", query, "--top-per-video", "1", "--json"])
    assert [hit["t"] for hit in json.loads(capsys.readouterr().out)] == [1.0]


def test_cli_image_cap_with_time_filter_and_sort(tmp_path, monkeypatch, capsys):
    vs, query = _make_indexed(tmp_path)
    red = Image.new("RGB", (8, 8), (255, 0, 0))
    vs.index.add(vs.encoder.encode_images([red]), [{"video": "/other.mp4", "t": 10.0}])
    monkeypatch.setattr(VidSearch, "load", lambda *args, **kwargs: vs)
    cli.main(["search", "--image", query, "--top-per-video", "1", "--from", "5", "--sort", "time", "--json"])
    assert [hit["t"] for hit in json.loads(capsys.readouterr().out)] == [9.0, 10.0]
