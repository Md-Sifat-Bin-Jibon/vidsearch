"""--offline: the network stays off, and a model that is not cached yet gives a clear exit."""
import os
import sys
import types

import pytest

from vidsearch import cli, offline
from vidsearch.ocr.easyocr_reader import EasyOCRReader

# What open_clip raises, wrapping huggingface_hub's error, when a model is not cached and the network is off.
REAL_MESSAGE = (
    "Failed to download weights for tag 'webli': Failed to download file (open_clip_pytorch_model.bin) "
    "for timm/ViT-SO400M-14-SigLIP-384. Last error: An error happened while trying to locate the file "
    "on the Hub and we cannot find the requested files in the local cache. Please check your connection "
    "and try again or make sure your Internet connection is on."
)


@pytest.fixture(autouse=True)
def fake_hub(monkeypatch):
    """Start every test online, with a stand-in huggingface_hub; monkeypatch undoes whatever a test changes."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    hub = types.ModuleType("huggingface_hub")
    hub.constants = types.SimpleNamespace(HF_HUB_OFFLINE=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return hub


class _FakeIndex:
    def search(self, query, k, **kwargs):
        return []


def _env():
    return {name: os.environ.get(name) for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}


def _spy_on_load(monkeypatch):
    """Record the offline variables at the moment the index (and so the model) is loaded."""
    seen = {}

    def load(cls, path, **kwargs):
        seen.update(_env())
        return _FakeIndex()

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(load))
    return seen


def _failing_load(monkeypatch, error):
    def load(cls, path, **kwargs):
        raise error

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(load))


# ---- the offline module ----


def test_is_offline_reads_either_variable(monkeypatch):
    assert offline.is_offline() is False
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert offline.is_offline() is True
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "true")
    assert offline.is_offline() is True


def test_enable_offline_sets_variables_and_patches_an_imported_hub(fake_hub):
    offline.enable_offline()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert fake_hub.constants.HF_HUB_OFFLINE is True


def test_enable_offline_works_when_the_hub_was_never_imported(monkeypatch):
    monkeypatch.delitem(sys.modules, "huggingface_hub")
    offline.enable_offline()
    assert os.environ["HF_HUB_OFFLINE"] == "1"


@pytest.mark.parametrize("name", ["LocalEntryNotFoundError", "OfflineModeIsEnabled"])
def test_error_names_from_huggingface_hub_are_recognised(name):
    error = type(name, (Exception,), {})("boom")
    assert offline.is_missing_model_error(error)


def test_real_open_clip_message_is_recognised():
    assert offline.is_missing_model_error(RuntimeError(REAL_MESSAGE))


def test_wrapped_errors_are_followed_through_their_cause():
    inner_type = type("OfflineModeIsEnabled", (ConnectionError,), {})
    try:
        try:
            raise inner_type("HTTP request blocked")
        except ConnectionError as inner:
            raise RuntimeError("Failed to download weights") from inner
    except RuntimeError as outer:
        assert offline.is_missing_model_error(outer)


def test_unrelated_errors_are_not_recognised():
    for error in (FileNotFoundError("clip.mp4"), ValueError("bad value"), OSError("disk full")):
        assert not offline.is_missing_model_error(error)


def test_exit_message_names_the_model_and_the_fix():
    message = str(offline.missing_model_exit(RuntimeError(REAL_MESSAGE)))
    assert message.startswith("Offline mode:")
    assert "ViT-SO400M-14-SigLIP-384" in message
    assert "without --offline" in message
    assert max(len(line) for line in message.splitlines()) <= 260


# ---- the command line ----


def test_search_flag_sets_the_variables_before_the_model_loads(monkeypatch, capsys, fake_hub):
    seen = _spy_on_load(monkeypatch)
    cli.main(["search", "anything", "--offline"])
    assert seen == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    assert fake_hub.constants.HF_HUB_OFFLINE is True
    assert "No matches found." in capsys.readouterr().out


def test_search_without_the_flag_stays_online(monkeypatch, fake_hub):
    seen = _spy_on_load(monkeypatch)
    cli.main(["search", "anything"])
    assert seen == {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
    assert fake_hub.constants.HF_HUB_OFFLINE is False


def test_index_flag_sets_the_variables_before_the_model_loads(monkeypatch):
    seen = {}

    class FakeVidSearch:
        def __init__(self, **kwargs):
            seen.update(_env())

        def add_path(self, path, **kwargs):
            pass

        def save(self, path, **kwargs):
            pass

    monkeypatch.setattr(cli, "VidSearch", FakeVidSearch)
    cli.main(["index", "videos/", "--offline"])
    assert seen == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def test_missing_model_exits_with_a_clear_message(monkeypatch):
    _failing_load(monkeypatch, RuntimeError(REAL_MESSAGE))
    with pytest.raises(SystemExit, match="Offline mode") as info:
        cli.main(["search", "anything", "--offline"])
    assert "ViT-SO400M-14-SigLIP-384" in str(info.value)


def test_missing_model_error_is_untouched_when_online(monkeypatch):
    _failing_load(monkeypatch, RuntimeError(REAL_MESSAGE))
    with pytest.raises(RuntimeError, match="Failed to download weights"):
        cli.main(["search", "anything"])


def test_unrelated_errors_pass_through_when_offline(monkeypatch):
    _failing_load(monkeypatch, FileNotFoundError("vectors.npy"))
    with pytest.raises(FileNotFoundError, match="vectors.npy"):
        cli.main(["search", "anything", "--offline"])


def test_existing_clear_exits_pass_through_when_offline(monkeypatch):
    _failing_load(monkeypatch, SystemExit("No index found at '.vidsearch'."))
    with pytest.raises(SystemExit, match="No index found"):
        cli.main(["search", "anything", "--offline"])


def test_environment_variable_alone_turns_on_the_clear_message(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _failing_load(monkeypatch, RuntimeError(REAL_MESSAGE))
    with pytest.raises(SystemExit, match="Offline mode"):
        cli.main(["search", "anything"])
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


# ---- EasyOCR keeps its own downloader ----


def test_easyocr_downloads_are_only_disabled_offline(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDSEARCH_CACHE", str(tmp_path))
    calls = {}

    class FakeReader:
        def __init__(self, languages, **kwargs):
            calls.clear()
            calls.update(kwargs)

    monkeypatch.setitem(sys.modules, "easyocr", types.SimpleNamespace(Reader=FakeReader))
    EasyOCRReader(["en"])
    assert "download_enabled" not in calls
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    EasyOCRReader(["en"])
    assert calls["download_enabled"] is False
