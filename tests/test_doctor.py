"""`vidsearch doctor`: diagnostics that must never crash and never touch a model."""
import os
import subprocess
import sys
import types

import pytest

from vidsearch import cli, doctor


def _fake_torch(cuda=True, mps=False):
    torch = types.ModuleType("torch")
    torch.__version__ = "9.9.9"
    torch.version = types.SimpleNamespace(cuda="12.4")
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda index: "FakeGPU")
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    return torch


def _info(**overrides):
    info = {
        "version": "0.2.0",
        "python": {"version": "3.12.1", "executable": "/venv/bin/python"},
        "platform": "Linux-test",
        "torch": {"version": "2.5.0", "cuda_build": None, "cuda": False, "cuda_device": None, "mps": False},
        "ffmpeg": {"path": "/usr/bin/ffmpeg", "version": "7.1"},
        "extras": {"pyav": True, "faiss": False, "chroma": False, "speech": True, "ocr": False, "app": False},
        "cache": {"path": "/home/u/.cache/huggingface/hub", "bytes": 800 * 1024 * 1024},
    }
    info.update(overrides)
    return info


@pytest.fixture(autouse=True)
def _bare_environment(monkeypatch, tmp_path):
    """Pretend torch, every extra and ffmpeg are missing and the model cache is empty; tests opt in to more."""
    for module in doctor.EXTRAS.values():
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))


# ---- torch ----


def test_torch_missing_is_none():
    assert doctor.torch_info() is None


def test_torch_with_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True))
    info = doctor.torch_info()
    assert info["version"] == "9.9.9"
    assert info["cuda"] is True
    assert info["cuda_device"] == "FakeGPU"
    assert info["cuda_build"] == "12.4"
    assert info["mps"] is False


def test_torch_with_mps_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=True))
    info = doctor.torch_info()
    assert info["cuda"] is False
    assert info["cuda_device"] is None
    assert info["mps"] is True


def test_broken_torch_is_reported_not_raised(monkeypatch):
    torch = _fake_torch()

    def boom():
        raise RuntimeError("driver exploded")

    torch.cuda.is_available = boom
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert "driver exploded" in doctor.torch_info()["error"]


# ---- ffmpeg ----


def test_ffmpeg_missing():
    assert doctor.ffmpeg_info() == {"path": None, "version": None}


def test_ffmpeg_version_is_parsed(monkeypatch):
    out = "ffmpeg version 7.1 Copyright (c) 2000-2026 the FFmpeg developers\nbuilt with gcc\n"
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        doctor.subprocess, "run", lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
    )
    assert doctor.ffmpeg_info() == {"path": "/usr/bin/ffmpeg", "version": "7.1"}


def test_ffmpeg_that_cannot_run_still_reports_its_path(monkeypatch):
    def broken(cmd, **kwargs):
        raise OSError("exec format error")

    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(doctor.subprocess, "run", broken)
    assert doctor.ffmpeg_info() == {"path": "/usr/bin/ffmpeg", "version": None}


# ---- extras ----


def test_extras_follow_installed_modules(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", types.ModuleType("faster_whisper"))
    extras = doctor.extras_status()
    assert extras["speech"] is True
    assert extras["ocr"] is False
    assert set(extras) == {"pyav", "scene", "faiss", "chroma", "lancedb", "speech", "ocr", "yt", "completion",
                           "app", "watch"}


# ---- model cache ----


def test_cache_dir_honours_hf_hub_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "custom"))
    assert doctor.hf_cache_dir() == str(tmp_path / "custom")


def test_cache_dir_falls_back_to_hf_home(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    assert doctor.hf_cache_dir() == str(tmp_path / "home" / "hub")


def test_cache_dir_uses_xdg_cache_home(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert doctor.hf_cache_dir() == str(tmp_path / "xdg" / "huggingface" / "hub")


def test_cache_dir_default_lives_under_the_home_folder(monkeypatch):
    for var in ("HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    assert doctor.hf_cache_dir().endswith(os.path.join("huggingface", "hub"))


def test_dir_size_skips_symlinks(tmp_path):
    blobs = tmp_path / "blobs"
    snapshot = tmp_path / "snapshots" / "rev"
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    (blobs / "abc").write_bytes(b"x" * 1000)
    try:
        os.symlink(os.path.join("..", "..", "blobs", "abc"), snapshot / "model.bin")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    assert doctor.dir_size(str(tmp_path)) == 1000


def test_dir_size_of_missing_folder_is_none(tmp_path):
    assert doctor.dir_size(str(tmp_path / "nope")) is None


# ---- report ----


def test_collect_with_nothing_installed_does_not_crash():
    info = doctor.collect()
    assert info["torch"] is None
    assert not any(info["extras"].values())
    assert info["ffmpeg"]["path"] is None
    assert info["cache"]["bytes"] is None
    assert "not installed" in doctor.render(info)


def test_render_shows_each_fact():
    text = doctor.render(_info())
    assert "0.2.0" in text
    assert "3.12.1  (/venv/bin/python)" in text
    assert "2.5.0" in text
    assert "7.1  (/usr/bin/ffmpeg)" in text
    assert "800.0 MB  (/home/u/.cache/huggingface/hub)" in text


def test_render_gives_an_install_hint_only_for_missing_extras():
    text = doctor.render(_info())
    assert 'pip install "vidsearch[ocr]"' in text
    assert 'pip install "vidsearch[speech]"' not in text


def test_render_explains_missing_pieces():
    text = doctor.render(_info(torch=None, ffmpeg={"path": None, "version": None}, cache={"path": "/c", "bytes": None}))
    assert "not installed" in text
    assert "not found  (needed for --export)" in text
    assert "not found  (/c)" in text


def test_render_reports_broken_torch():
    text = doctor.render(_info(torch={"error": "RuntimeError: boom"}))
    assert "broken install: RuntimeError: boom" in text


def test_render_shows_cuda_device_and_build():
    torch = {"version": "2.5.0", "cuda_build": "12.4", "cuda": True, "cuda_device": "FakeGPU", "mps": True}
    text = doctor.render(_info(torch=torch))
    assert "available: FakeGPU  (torch built for CUDA 12.4)" in text
    assert "not available" not in text


# ---- CLI ----


def test_doctor_command_prints_the_report(monkeypatch, capsys):
    monkeypatch.setattr(cli.doctor, "collect", lambda: _info())
    cli.main(["doctor"])
    out = capsys.readouterr().out
    assert "python" in out
    assert "optional extras" in out


# ---- module lookup ----


def test_has_module_asks_the_real_import_system_when_nothing_is_faked():
    assert doctor._has_module("this") is True  # stdlib module, found without being imported
    assert doctor._has_module("vidsearch_no_such_module") is False
