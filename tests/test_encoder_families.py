"""openai_clip / eva02_clip encoder plugins request the right open_clip checkpoints, offline (issue #47)."""
import sys
import types

import pytest

from vidsearch.encoders.families import EVA02CLIPEncoder, OpenAICLIPEncoder
from vidsearch.registry import ENCODERS, get


class _FakeModel:
    def __init__(self):
        self.device = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self


class _FakeOpenClip(types.ModuleType):
    def __init__(self):
        super().__init__("open_clip")
        self.calls = []

    def create_model_and_transforms(self, model, pretrained=None, **kwargs):
        self.calls.append((model, pretrained))
        return _FakeModel(), None, object()

    def get_tokenizer(self, model):
        return lambda texts: texts


class _FakeTorch(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.cuda = types.SimpleNamespace(is_available=lambda: False)


@pytest.fixture
def fake_open_clip(monkeypatch):
    oc = _FakeOpenClip()
    monkeypatch.setitem(sys.modules, "open_clip", oc)
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    return oc


def test_plugins_are_registered():
    assert "openai_clip" in ENCODERS
    assert "eva02_clip" in ENCODERS


def test_openai_clip_defaults(fake_open_clip):
    enc = OpenAICLIPEncoder()
    assert fake_open_clip.calls == [("ViT-L-14", "openai")]
    assert enc.device == "cpu"  # fake torch reports no CUDA
    assert enc.model.device == "cpu"


def test_eva02_clip_defaults(fake_open_clip):
    enc = EVA02CLIPEncoder()
    assert fake_open_clip.calls == [("EVA02-E-14", "laion2b_s9b_b144k")]
    assert enc.device == "cpu"


def test_model_and_pretrained_overrides_pass_through(fake_open_clip):
    OpenAICLIPEncoder(model="ViT-B-32", pretrained="openai")
    EVA02CLIPEncoder(model="EVA02-L-14", pretrained="laion2b_s32b_b82k")
    assert fake_open_clip.calls == [
        ("ViT-B-32", "openai"),
        ("EVA02-L-14", "laion2b_s32b_b82k"),
    ]


def test_registry_construction_uses_defaults(fake_open_clip):
    enc = get(ENCODERS, "openai_clip")
    assert isinstance(enc, OpenAICLIPEncoder)
    assert fake_open_clip.calls == [("ViT-L-14", "openai")]


def test_siglip_defaults_are_untouched():
    import inspect

    from vidsearch.encoders.siglip import SigLIPEncoder

    params = inspect.signature(SigLIPEncoder.__init__).parameters
    assert params["model"].default == "ViT-B-16-SigLIP"
    assert params["pretrained"].default == "webli"
