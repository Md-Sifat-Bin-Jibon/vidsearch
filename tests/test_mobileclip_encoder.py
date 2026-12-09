"""The mobileclip encoder plugin requests the open_clip MobileCLIP checkpoint, offline (issue #4)."""
import sys
import types

import pytest

from vidsearch.encoders.mobileclip import MobileCLIPEncoder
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

    def create_model_and_transforms(self, model, pretrained=None, cache_dir=None):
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


def test_mobileclip_is_registered():
    assert "mobileclip" in ENCODERS


def test_mobileclip_defaults_match_open_clip_table(fake_open_clip):
    """Exact names from open_clip's pretrained table: MobileCLIP-S1 / datacompdr."""
    enc = MobileCLIPEncoder()
    assert fake_open_clip.calls == [("MobileCLIP-S1", "datacompdr")]
    assert enc.device == "cpu"


def test_registry_construction_uses_defaults(fake_open_clip):
    get(ENCODERS, "mobileclip")
    assert fake_open_clip.calls == [("MobileCLIP-S1", "datacompdr")]


def test_model_and_pretrained_overrides(fake_open_clip):
    MobileCLIPEncoder(model="MobileCLIP-S2", pretrained="datacompdr")
    assert fake_open_clip.calls == [("MobileCLIP-S2", "datacompdr")]
