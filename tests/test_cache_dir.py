import os
import sys
import types

from vidsearch import cli, doctor
from vidsearch.cache import cache_dir
from vidsearch.encoders.siglip import SigLIPEncoder
from vidsearch.ocr.easyocr_reader import EasyOCRReader
from vidsearch.transcribers.whisper import WhisperTranscriber


def test_cache_dir_unset(monkeypatch):
    monkeypatch.delenv("VIDSEARCH_CACHE", raising=False)
    assert cache_dir("open_clip") is None


def test_cache_dir_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDSEARCH_CACHE", str(tmp_path))
    assert cache_dir("whisper") == str(tmp_path / "whisper")


def test_cache_dir_explicit_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDSEARCH_CACHE", str(tmp_path / "env"))
    assert cache_dir("easyocr", str(tmp_path / "flag")) == str(tmp_path / "flag" / "easyocr")


def _fake_siglip(monkeypatch, captured):
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))

    class _Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    def create(model, pretrained=None, cache_dir=None):
        captured["cache_dir"] = cache_dir
        return _Model(), None, None

    open_clip = types.SimpleNamespace(create_model_and_transforms=create, get_tokenizer=lambda model: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "open_clip", open_clip)


def test_siglip_uses_vidsearch_cache(monkeypatch, tmp_path):
    captured = {}
    _fake_siglip(monkeypatch, captured)
    monkeypatch.setenv("VIDSEARCH_CACHE", str(tmp_path))
    SigLIPEncoder()
    assert captured["cache_dir"] == str(tmp_path / "open_clip")


def test_siglip_no_cache_dir_by_default(monkeypatch):
    captured = {}
    _fake_siglip(monkeypatch, captured)
    monkeypatch.delenv("VIDSEARCH_CACHE", raising=False)
    SigLIPEncoder()
    assert captured["cache_dir"] is None


def test_whisper_uses_vidsearch_cache(monkeypatch, tmp_path):
    captured = {}

    class _WhisperModel:
        def __init__(self, model, device=None, compute_type=None, download_root=None):
            captured["download_root"] = download_root

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_WhisperModel))
    monkeypatch.setenv("VIDSEARCH_CACHE", str(tmp_path))
    WhisperTranscriber()
    assert captured["download_root"] == str(tmp_path / "whisper")


def test_easyocr_uses_vidsearch_cache(monkeypatch, tmp_path):
    captured = {}

    class _Reader:
        def __init__(self, languages, gpu=False, verbose=False, model_storage_directory=None):
            captured["model_storage_directory"] = model_storage_directory

    monkeypatch.setitem(sys.modules, "easyocr", types.SimpleNamespace(Reader=_Reader))
    monkeypatch.setenv("VIDSEARCH_CACHE", str(tmp_path))
    EasyOCRReader()
    assert captured["model_storage_directory"] == str(tmp_path / "easyocr")


def test_cli_cache_dir_sets_env(monkeypatch, tmp_path):
    class _FakeIndex:
        def search(self, query, k, **kwargs):
            return []

    monkeypatch.setenv("VIDSEARCH_CACHE", "before")
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    cli.main(["search", "anything", "--cache-dir", str(tmp_path)])
    assert os.environ["VIDSEARCH_CACHE"] == str(tmp_path)


def test_doctor_reports_vidsearch_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDSEARCH_CACHE", str(tmp_path))
    assert doctor.hf_cache_dir() == str(tmp_path / "open_clip")
