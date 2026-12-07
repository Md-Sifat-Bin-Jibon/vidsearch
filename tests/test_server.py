"""Tests for the REST API behind `vidsearch serve` (issue #21). They run offline with a stub encoder."""
import io
import sys

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli, server
from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.array([1.0, 0.9, 0.8, 0.7], dtype="float32") for _ in texts]

    def encode_images(self, imgs):
        return [np.array([0.7, 0.8, 0.9, 1.0], dtype="float32") for _ in imgs]


def _vs():
    """VidSearch with a stub encoder and two frames each of two videos; no transcript or on-screen text."""
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.index = NumpyIndex()
    vs.index.add(
        np.eye(4, dtype="float32"),
        [
            {"video": "/v/cat.mp4", "t": 0.0},
            {"video": "/v/dog.mp4", "t": 10.0},
            {"video": "/v/cat.mp4", "t": 20.0},
            {"video": "/v/dog.mp4", "t": 30.0},
        ],
    )
    vs.transcript = TranscriptIndex()
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    return vs


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("uvicorn")
    pytest.importorskip("python_multipart")
    from fastapi.testclient import TestClient

    return TestClient(server.create_app(_vs()))


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, format="PNG")
    return buf.getvalue()


def test_search_returns_ranked_results(client):
    r = client.get("/search", params={"q": "a cat", "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == "a cat"
    assert [(h["video"], h["t"]) for h in body["results"]] == [("/v/cat.mp4", 0.0), ("/v/dog.mp4", 10.0)]
    assert body["results"][0]["time"] == "0:00" and body["results"][0]["source"] == "visual"


def test_search_filters_by_video(client):
    r = client.get("/search", params={"q": "anything", "video": "dog*"})
    assert r.status_code == 200
    assert {h["video"] for h in r.json()["results"]} == {"/v/dog.mp4"}


_BAD_PARAMS = [{}, {"q": ""}, {"q": "x", "k": 0}, {"q": "x", "k": 101}, {"q": "x", "mode": "nope"}]


@pytest.mark.parametrize("params", _BAD_PARAMS)
def test_search_rejects_bad_parameters(client, params):
    assert client.get("/search", params=params).status_code == 422


def test_search_reports_missing_transcript_as_400(client):
    r = client.get("/search", params={"q": "x", "mode": "speech"})
    assert r.status_code == 400
    assert "no transcript" in r.json()["detail"]


def test_search_image_accepts_an_upload(client):
    r = client.post("/search/image", params={"k": 1}, files={"file": ("photo.png", _png(), "image/png")})
    assert r.status_code == 200
    assert [(h["video"], h["t"]) for h in r.json()["results"]] == [("/v/dog.mp4", 30.0)]


def test_search_image_rejects_a_non_image(client):
    r = client.post("/search/image", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert r.status_code == 400
    assert r.json()["detail"] == "The upload is not a readable image."


def test_search_image_rejects_a_large_upload(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_IMAGE_BYTES", 16)
    r = client.post("/search/image", files={"file": ("photo.png", _png(), "image/png")})
    assert r.status_code == 413


def test_search_image_requires_a_file(client):
    assert client.post("/search/image").status_code == 422


def test_cli_serve_passes_arguments(monkeypatch):
    called = {}
    monkeypatch.setattr(server, "serve", lambda db, host, port: called.update(db=db, host=host, port=port))
    cli.main(["serve", "--db", "idx", "--port", "9000"])
    assert called == {"db": "idx", "host": "127.0.0.1", "port": 9000}


def test_serve_without_the_extra_gives_an_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastapi", None)
    monkeypatch.setattr(server, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match=r"vidsearch\[serve\]"):
        server.serve("does-not-matter")
